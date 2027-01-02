// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The progress-aware results-fetch machinery of the completion handler.
//!
//! Port of the Python AIPerf operator's completion-fetch handler: the
//! fetch-retry loop that tolerates a controller taking minutes to finalize
//! its export by retrying while the on-disk byte count keeps growing, the
//! cancellation races that let a CR deletion interrupt in-flight fetches,
//! and the coercion of every terminal fetch failure into a
//! [`ControllerFetchResult`] carrying partial state.
//!
//! # The client seam
//!
//! The actual HTTP surface — the operator→controller progress client and its
//! bounded, lease-counted cache — is owned by `operator::http`
//! (the Python operator's progress client and its client cache), and the call
//! shapes the completion pipeline needs from it (`ResultsFetchClient`,
//! `ResultsFetchClients`, and the process-wide install slot) live in
//! `crate::operator::engine::fetch_client`. That is the port surface's lowest
//! owner: it describes what a fetch client IS, not what a handler decides, and
//! keeping it in the engine is what lets `operator::http` implement it
//! without an edge back up into this crate. This mirrors the Python
//! architecture, where the client cache is a module-level singleton every
//! handler reaches through; here the registry is explicit and lives on the
//! engine's single `LocalSet` thread.
//!
//! # Clock discipline
//!
//! Every delay routes through the injected
//! [`EngineClock`]. The retry
//! sleep jitter is `delay * (0.8 + 0.4 * draw)` with `draw` uniform in
//! `[0, 1)` — Python's `random.uniform(0.8, 1.2)`. The draw is injected so
//! tests pin it; production draws from `rand` (an attempt-indexed sequence
//! would give every concurrent caller the same delay and defeat the
//! dispersion).

use std::cell::RefCell;
use std::future::Future;
use std::path::Path;
use std::rc::Rc;
use std::time::Duration;

use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::error::HandlerError;
use crate::operator::handlers::reconcile::completion_retry::{self, StreakUpdate};
use crate::operator::handlers::reconcile::results_flags::KeyExportNames;
use aiperf_core::cpython_compat::repr::{value_is_truthy, value_str};
use aiperf_results::results_layout::{epoch_key_from_body, run_dir};
use serde_json::Value;
use tokio::sync::watch;

use crate::operator::engine::cancellation::CancellationRegistry;
use crate::operator::engine::fetch_client::{
    FetchError, FetchErrorKind, ResultsFetchClient, ResultsFetchClients, fetch_clients,
};
use crate::operator::handlers::context::HandlerContext;
use futures::FutureExt as _;

/// The result of fetching metrics and artifacts from a controller pod.
///
/// Ports `runtime_models.ControllerFetchResult`. A partial fetch can set
/// `downloaded` while still carrying an `error`; the error is authoritative
/// for the completion verdict.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ControllerFetchResult {
    /// The `/api/metrics` envelope, when the controller returned one.
    pub metrics: Option<Value>,
    /// Relative paths of the final result files on the operator PVC.
    pub downloaded: Vec<String>,
    /// Relative paths of checkpoint artifacts (under `checkpoints/`).
    pub checkpoints: Vec<String>,
    /// The fetch failure, or empty on success.
    pub error: String,
}

impl ControllerFetchResult {
    /// A cancelled fetch carrying whatever partial state was accumulated.
    fn cancelled(state: &FetchState) -> Self {
        Self {
            metrics: state.metrics.clone(),
            downloaded: state.downloaded.clone().unwrap_or_default(),
            checkpoints: state.checkpoints.clone().unwrap_or_default(),
            error: "Cancelled by CR deletion".to_owned(),
        }
    }
}

/// Raised when results are partially fetched (metrics or files missing).
///
/// Ports `_completion_fetch._IncompleteResultsError`, including the
/// error-message phrasing per partial-progress shape.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IncompleteResults {
    /// The metrics payload fetched so far (`None`/falsy when not attempted).
    pub metrics: Option<Value>,
    /// The final files downloaded so far.
    pub downloaded: Vec<String>,
    /// The checkpoint files downloaded so far.
    pub checkpoints: Vec<String>,
}

impl IncompleteResults {
    /// Convert to a fetch result with the appropriate error message.
    ///
    /// Ports `_IncompleteResultsError.to_fetch_result`, including its
    /// truthiness semantics: an empty-but-present metrics mapping counts as
    /// "no metrics".
    #[must_use]
    pub fn into_fetch_result(self, job_id: &str) -> ControllerFetchResult {
        let has_metrics = self.metrics.as_ref().is_some_and(value_is_truthy);
        let error = if !has_metrics && self.downloaded.is_empty() {
            tracing::warn!("No metrics or files retrieved for {job_id}");
            "Failed to fetch results"
        } else if !has_metrics {
            tracing::warn!(
                job_id = %job_id,
                downloaded = self.downloaded.len(),
                "Metrics fetch failed, files downloaded"
            );
            "Failed to fetch metrics (files downloaded)"
        } else if self.downloaded.is_empty() {
            tracing::warn!(job_id = %job_id, "File download failed, metrics retrieved");
            "Failed to download result files (metrics fetched)"
        } else {
            ""
        };
        ControllerFetchResult {
            metrics: self.metrics,
            downloaded: self.downloaded,
            checkpoints: self.checkpoints,
            error: error.to_owned(),
        }
    }
}

/// One fetch attempt's outcome, as classified by the retry loop.
///
/// Ports the exception taxonomy of `_completion_fetch._try_fetch_once`:
/// `Cancelled` is the CR-deletion interrupt (`_FetchCancelled`) and aborts
/// the loop immediately; every other failure — the named transient set AND
/// any unexpected error — counts as a no-progress attempt whose last instance
/// surfaces when the stagnation limit stalls the loop.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum FetchFailure {
    /// CR deletion interrupted the fetch (`_FetchCancelled`).
    #[error("cancelled by CR deletion")]
    Cancelled,
    /// Results partially fetched; carries the partial state
    /// (`_IncompleteResultsError`).
    #[error("incomplete results")]
    Incomplete(IncompleteResults),
    /// Any other fetch failure, tolerated as a no-progress attempt.
    #[error("{0}")]
    Other(#[from] FetchError),
}

/// The mutable state shared across the retry loop's attempts.
///
/// Ports the `state` dict of `_completion_fetch.fetch_results_with_retry`:
/// `None` (not yet attempted) vs `Some([])` (attempted, nothing fetched) is
/// load-bearing — a valid empty download list must not read as "not yet
/// fetched".
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FetchState {
    /// The metrics payload, once fetched.
    pub metrics: Option<Value>,
    /// The final files downloaded, once a download ran.
    pub downloaded: Option<Vec<String>>,
    /// The checkpoint files downloaded, once a download ran.
    pub checkpoints: Option<Vec<String>>,
}

/// The retry-loop tuning, mirrored from `OperatorEnvironment.RESULTS`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FetchRetrySettings {
    /// Delay before the first retry (`RETRY_DELAY`).
    pub initial_delay_seconds: f64,
    /// Backoff cap (`RETRY_MAX_DELAY_SECONDS`).
    pub max_delay_seconds: f64,
    /// Backoff multiplier (`RETRY_BACKOFF_MULTIPLIER`).
    pub backoff_multiplier: f64,
    /// Consecutive no-progress attempts tolerated (`max(MAX_RETRIES, 1)`).
    pub stagnation_limit: u32,
}

/// Total bytes of all files under `dest_dir`; 0 if the dir does not exist.
///
/// Ports `_completion_fetch._snapshot_bytes`: a file that vanishes between
/// the walk and the stat is skipped silently, and symlinked directories are
/// not descended (pathlib `rglob` does not follow them) while a symlinked
/// *file* still counts (`Path.is_file()` follows the link).
#[must_use]
pub fn snapshot_bytes(dest_dir: &Path) -> u64 {
    if !dest_dir.exists() {
        return 0;
    }
    let mut total = 0_u64;
    let mut stack = vec![dest_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) => {
                if error.kind() != std::io::ErrorKind::NotFound {
                    tracing::warn!(directory = %dir.display(), %error, "failed to list results snapshot directory");
                }
                continue;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    tracing::warn!(directory = %dir.display(), %error, "failed to read results snapshot directory entry");
                    continue;
                }
            };
            let path = entry.path();
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                stack.push(path);
                continue;
            }
            if !path.is_file() {
                continue;
            }
            if let Ok(metadata) = path.metadata() {
                total += metadata.len();
            }
        }
    }
    total
}

/// Split downloaded paths into final files and checkpoint files.
///
/// Ports `_completion_fetch._split_downloaded`: anything under the
/// `checkpoints/` prefix is a checkpoint.
#[must_use]
pub fn split_downloaded(paths: Option<&[String]>) -> (Vec<String>, Vec<String>) {
    let mut final_files = Vec::new();
    let mut checkpoint_files = Vec::new();
    for path in paths.unwrap_or(&[]) {
        if path.starts_with(&format!(
            "{}/",
            aiperf_results::results_layout::CHECKPOINTS_DIR_NAME
        )) {
            checkpoint_files.push(path.clone());
        } else {
            final_files.push(path.clone());
        }
    }
    (final_files, checkpoint_files)
}

/// Merge a new download batch into the accumulated list.
///
/// Ports `_completion_fetch._merge_downloaded`, including its truthiness
/// edges: an absent OR empty `new` leaves `current` untouched; an absent OR
/// empty `current` yields a copy of `new`; otherwise the sorted set union.
#[must_use]
pub fn merge_downloaded(current: Option<&[String]>, new: &[String]) -> Option<Vec<String>> {
    if new.is_empty() {
        return current.map(<[String]>::to_vec);
    }
    let Some(current) = current.filter(|current| !current.is_empty()) else {
        return Some(new.to_vec());
    };
    Some(
        current
            .iter()
            .chain(new.iter())
            .cloned()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect(),
    )
}

/// Raise [`FetchFailure::Cancelled`] when the job's cancellation flag is set.
///
/// Ports `_completion_fetch._raise_if_cancelled`.
fn raise_if_cancelled(is_cancelled: Option<&dyn Fn() -> bool>) -> Result<(), FetchFailure> {
    if is_cancelled.is_some_and(|is_cancelled| is_cancelled()) {
        return Err(FetchFailure::Cancelled);
    }
    Ok(())
}

/// [`snapshot_bytes`] off the engine's single-threaded `LocalSet`. The walk
/// visits every file under `dest_dir` and runs twice per retry attempt, so it
/// takes the crate's blocking-pool discipline (the same `spawn_blocking`
/// wrapper `completion`'s disk/SQLite steps use) even though the Python
/// `_snapshot_bytes` is synchronous.
async fn snapshot_bytes_off_loop(dest_dir: &Path) -> Result<u64, FetchFailure> {
    let dest_dir = dest_dir.to_path_buf();
    tokio::task::spawn_blocking(move || snapshot_bytes(&dest_dir))
        .await
        .map_err(|error| {
            FetchFailure::Other(FetchError::other(format!(
                "byte-count snapshot task failed: {error}"
            )))
        })
}

/// Await `operation` while allowing the job cancellation watch to win.
///
/// Ports `_completion_fetch._await_or_cancel`: without a watch the operation
/// is awaited directly; with one, the first completion wins and a dropped
/// sender (the registry evicted an unarmed flag, which can never be armed
/// again) degrades to awaiting the operation. The biased select reproduces
/// `asyncio.wait(FIRST_COMPLETED)`'s tie-break — `if operation_task in done`
/// prefers the operation when both finish in the same pass, so a completed
/// fetch never reports `Cancelled` — where an unbiased `select!` would pick
/// randomly. Python also cancels and awaits the losing operation task;
/// dropping the future is the Rust teardown (its destructors run
/// synchronously). `pub(crate)` for the completion pipeline's final
/// phase-progress refresh, which races the same watch.
pub(crate) async fn await_or_cancel<T>(
    operation: impl Future<Output = T>,
    cancellation: Option<&mut watch::Receiver<bool>>,
) -> Result<T, FetchFailure> {
    let Some(receiver) = cancellation else {
        return Ok(operation.await);
    };
    tokio::select! {
        biased;
        result = operation => Ok(result),
        _armed = async {
            // An already-armed flag cancels a pending operation, but an
            // operation that finishes on its first poll still wins (the
            // Python operation task is always started and stepped once).
            if *receiver.borrow() {
                return;
            }
            loop {
                if receiver.changed().await.is_err() {
                    // The sender is gone and the flag was unarmed; no
                    // cancellation can arrive on this receiver anymore.
                    std::future::pending::<()>().await;
                }
                if *receiver.borrow() {
                    return;
                }
            }
        } => Err(FetchFailure::Cancelled),
    }
}

/// The production jitter draw: a fresh uniform sample from `[0, 1)` per
/// sleep, matching `random.uniform`'s source. Kept behind a function pointer
/// so the retry loop's tests pin the draw instead of depending on the RNG.
#[must_use]
pub fn random_jitter_draw() -> f64 {
    rand::random::<f64>()
}

/// Retry `fetch_once` until it returns, or until no progress has been made
/// for `settings.stagnation_limit` consecutive attempts.
///
/// Ports `_completion_fetch._fetch_with_progress_aware_retry`. Progress is
/// the total byte count under `dest_dir` growing: a controller finalizing a
/// large export keeps the count climbing, so retries continue past any fixed
/// attempt budget; only a flat count across `stagnation_limit` consecutive
/// attempts gives up, surfacing the last attempt's failure.
///
/// `is_cancelled` is polled between attempts and the cancellation watch races
/// each backoff sleep; either route aborts promptly so a CR deletion never
/// blocks behind the full stagnation window. The top-of-loop and post-attempt
/// cancellation branches run one FINAL `fetch_once` and return whatever it
/// produces — the fetch itself short-circuits into the cancelled result
/// shape.
#[allow(clippy::too_many_arguments)]
pub async fn fetch_with_progress_aware_retry<F, Fut>(
    clock: &EngineClock,
    mut fetch_once: F,
    dest_dir: &Path,
    description: &str,
    is_cancelled: Option<&dyn Fn() -> bool>,
    mut cancellation: Option<watch::Receiver<bool>>,
    settings: &FetchRetrySettings,
    jitter: &dyn Fn() -> f64,
) -> Result<ControllerFetchResult, FetchFailure>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<ControllerFetchResult, FetchFailure>>,
{
    let mut delay = settings.initial_delay_seconds;
    let mut attempt = 0_u64;
    let mut no_progress_streak = 0_u32;
    let mut last_bytes = snapshot_bytes_off_loop(dest_dir).await?;
    loop {
        if is_cancelled.is_some_and(|is_cancelled| is_cancelled()) {
            return fetch_once().await;
        }
        attempt += 1;
        // `_try_fetch_once`: Cancelled propagates; every other failure counts
        // as a no-progress attempt and is remembered as the pending error.
        let pending = match fetch_once().await {
            Ok(result) => return Ok(result),
            Err(FetchFailure::Cancelled) => return Err(FetchFailure::Cancelled),
            Err(failure) => {
                tracing::debug!(
                    description,
                    attempt,
                    error = %failure,
                    "fetch attempt failed; treating as no-progress"
                );
                failure
            }
        };
        if is_cancelled.is_some_and(|is_cancelled| is_cancelled()) {
            return fetch_once().await;
        }
        let bytes_now = snapshot_bytes_off_loop(dest_dir).await?;
        match completion_retry::update_progress_streak(
            bytes_now,
            last_bytes,
            no_progress_streak,
            settings.stagnation_limit,
        ) {
            StreakUpdate::Progress => {
                tracing::debug!(
                    description,
                    attempt,
                    last_bytes,
                    bytes_now,
                    delay,
                    "fetch progressing; retrying"
                );
                no_progress_streak = 0;
            }
            StreakUpdate::Stagnating(streak) => {
                tracing::debug!(
                    description,
                    attempt,
                    bytes_now,
                    streak,
                    limit = settings.stagnation_limit,
                    "no new bytes"
                );
                no_progress_streak = streak;
            }
            StreakUpdate::Stalled => {
                tracing::warn!(
                    description,
                    bytes_now,
                    streak = settings.stagnation_limit,
                    "fetch stalled for consecutive attempts — giving up"
                );
                return Err(pending);
            }
        }
        last_bytes = bytes_now;
        await_or_cancel(
            clock.sleep(Duration::from_secs_f64(delay * (0.8 + 0.4 * jitter()))),
            cancellation.as_mut(),
        )
        .await?;
        delay = completion_retry::next_backoff_delay(
            delay,
            settings.backoff_multiplier,
            settings.max_delay_seconds,
        );
    }
}

/// Drive [`fetch_with_progress_aware_retry`] and convert all failures into a
/// [`ControllerFetchResult`] carrying whatever partial state was accumulated,
/// rather than re-raising into the reconcile.
///
/// Ports `_completion_fetch._run_fetch_loop_safely`.
#[allow(clippy::too_many_arguments)]
pub async fn run_fetch_loop_safely<F, Fut>(
    clock: &EngineClock,
    fetch_once: F,
    dest_dir: &Path,
    job_id: &str,
    settings: &FetchRetrySettings,
    is_cancelled: &dyn Fn() -> bool,
    state: &Rc<RefCell<FetchState>>,
    cancellation: Option<watch::Receiver<bool>>,
    jitter: &dyn Fn() -> f64,
) -> ControllerFetchResult
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<ControllerFetchResult, FetchFailure>>,
{
    let description = format!("results fetch for {job_id}");
    match fetch_with_progress_aware_retry(
        clock,
        fetch_once,
        dest_dir,
        &description,
        Some(is_cancelled),
        cancellation,
        settings,
        jitter,
    )
    .await
    {
        Ok(result) => result,
        Err(FetchFailure::Cancelled) => ControllerFetchResult::cancelled(&state.borrow()),
        Err(FetchFailure::Incomplete(incomplete)) => incomplete.into_fetch_result(job_id),
        Err(FetchFailure::Other(error)) => {
            tracing::warn!(job_id = %job_id, error = %error, "Results fetch failed");
            let state = state.borrow();
            ControllerFetchResult {
                metrics: state.metrics.clone(),
                downloaded: state.downloaded.clone().unwrap_or_default(),
                checkpoints: state.checkpoints.clone().unwrap_or_default(),
                error: format!("Failed to fetch results: {error}"),
            }
        }
    }
}

/// One full fetch attempt: metrics (once) plus downloads into `dest_dir`.
///
/// Ports `_completion_fetch._fetch_once_into_state`: short-circuits on
/// cancellation, accumulates metrics + downloads into the shared `state`, and
/// fails with [`FetchFailure::Incomplete`] while the key export files are not
/// present yet.
#[allow(clippy::too_many_arguments)]
pub async fn fetch_once_into_state(
    ctx: &HandlerContext,
    clients: &Rc<dyn ResultsFetchClients>,
    key: &str,
    controller_host: &str,
    dest_dir: &Path,
    progress_client: &Rc<dyn ResultsFetchClient>,
    state: &Rc<RefCell<FetchState>>,
    key_files: &[&str],
    cancellation: Option<watch::Receiver<bool>>,
) -> Result<ControllerFetchResult, FetchFailure> {
    let is_cancelled = || ctx.cancellation().is_requested(key);
    if is_cancelled() {
        return Ok(ControllerFetchResult::cancelled(&state.borrow()));
    }

    if state.borrow().metrics.is_none() {
        let mut rx = cancellation.clone();
        let metrics = await_or_cancel(progress_client.get_metrics(controller_host), rx.as_mut())
            .await?
            .map_err(FetchFailure::Other)?;
        // Only the unqualified envelope is the final profiling cut. Native
        // pre-terminal `live` snapshots and any other qualified envelope are
        // not report metrics, so never cache them as such.
        state.borrow_mut().metrics =
            metrics.filter(|metrics| metrics.get("snapshot_kind").is_none());
    }

    raise_if_cancelled(Some(&is_cancelled))?;

    download_final_and_sidecar(
        ctx,
        clients,
        progress_client,
        controller_host,
        dest_dir,
        state,
        key_files,
        &is_cancelled,
        cancellation,
    )
    .await?;

    let state = state.borrow();
    if let Some(downloaded) = &state.downloaded {
        if key_files
            .iter()
            .any(|key| downloaded.iter().any(|d| d == key))
        {
            return Ok(ControllerFetchResult {
                metrics: state.metrics.clone(),
                downloaded: downloaded.clone(),
                checkpoints: state.checkpoints.clone().unwrap_or_default(),
                error: String::new(),
            });
        }
        tracing::info!(
            downloaded = downloaded.len(),
            "Downloaded files but missing key export files, retrying"
        );
    }
    Err(FetchFailure::Incomplete(IncompleteResults {
        metrics: state.metrics.clone(),
        downloaded: state.downloaded.clone().unwrap_or_default(),
        checkpoints: state.checkpoints.clone().unwrap_or_default(),
    }))
}

/// Download results via the primary client, then supplement them with the
/// sidecar's recursive harvest. A distinct sidecar is queried even after the
/// primary supplies a key export, so logs, phases, and raw records are not lost.
///
/// Ports `_completion_fetch._download_final_and_sidecar`. The results-volume
/// check comes FIRST and names the missing mount: returning silently there is
/// fatal and invisible (nothing creates the directory, byte growth stays at
/// zero, and the loop eventually gives up with a generic "Failed to fetch
/// results"). The sidecar fallback runs only when the sidecar port differs
/// from the API port (`RESULTS_SIDECAR != API_SERVICE`).
///
/// A primary listing that could not be obtained
/// ([`FetchErrorKind::Unavailable`]) does not abort the attempt: the sidecar
/// is a separate service, so a controller API outage with a healthy sidecar
/// still recovers its files. The primary failure is retained and surfaces
/// unless the sidecar independently supplies the required results. Reporting
/// it immediately instead would exhaust the fetch loop's stagnation budget
/// without ever requesting recoverable sidecar files.
#[allow(clippy::too_many_arguments)]
async fn download_final_and_sidecar(
    ctx: &HandlerContext,
    clients: &Rc<dyn ResultsFetchClients>,
    progress_client: &Rc<dyn ResultsFetchClient>,
    controller_host: &str,
    dest_dir: &Path,
    state: &Rc<RefCell<FetchState>>,
    key_files: &[&str],
    is_cancelled: &dyn Fn() -> bool,
    mut cancellation: Option<watch::Receiver<bool>>,
) -> Result<(), FetchFailure> {
    if !ctx.results_dir().exists() {
        return Err(FetchFailure::Other(FetchError::other(format!(
            "operator results directory {} does not exist (results volume not mounted)",
            ctx.results_dir().display()
        ))));
    }

    raise_if_cancelled(Some(is_cancelled))?;
    // A primary listing that could not be obtained is NOT an empty download,
    // but it is also not necessarily terminal: the results sidecar is a
    // separate service on its own port, and "the controller API is down while
    // the sidecar is healthy" is exactly the case the fallback exists for.
    // Remember the failure and let the sidecar try; it is retained below
    // unless the sidecar independently supplies the required results.
    //
    // Only the "listing unknown" class is recoverable this way. A decode
    // failure is the class the harvest handlers must never degrade to a
    // zero-file result, so it still propagates immediately.
    let primary_failure = match await_or_cancel(
        progress_client.download_all_results(controller_host, dest_dir),
        cancellation.as_mut(),
    )
    .await?
    {
        Ok(downloaded) => {
            if !downloaded.is_empty() {
                let (final_files, checkpoint_files) = split_downloaded(Some(&downloaded));
                let mut state = state.borrow_mut();
                state.downloaded = merge_downloaded(state.downloaded.as_deref(), &final_files);
                state.checkpoints =
                    merge_downloaded(state.checkpoints.as_deref(), &checkpoint_files);
            }
            None
        }
        Err(error) if error.kind == FetchErrorKind::Unavailable => Some(error),
        Err(error) => return Err(FetchFailure::Other(error)),
    };

    raise_if_cancelled(Some(is_cancelled))?;
    if ctx.manifest().ports.results_sidecar == ctx.manifest().ports.api_service {
        // No separate sidecar to fall back to: an unknown primary listing is
        // reported, never laundered into an empty success.
        return match primary_failure {
            Some(error) => Err(FetchFailure::Other(error)),
            None => Ok(()),
        };
    }

    let sidecar_downloaded = {
        let sidecar_client = clients.sidecar_client();
        await_or_cancel(
            sidecar_client.download_all_results(controller_host, dest_dir),
            cancellation.as_mut(),
        )
        .await?
    };
    match sidecar_downloaded {
        Ok(sidecar_downloaded) => {
            if !sidecar_downloaded.is_empty() {
                let (final_files, checkpoint_files) = split_downloaded(Some(&sidecar_downloaded));
                let mut state = state.borrow_mut();
                state.downloaded = merge_downloaded(state.downloaded.as_deref(), &final_files);
                state.checkpoints =
                    merge_downloaded(state.checkpoints.as_deref(), &checkpoint_files);
            }
            // The sidecar answered. It recovers the attempt only when it
            // independently supplied the required results; otherwise an
            // unknown primary listing stays the honest failure.
            let has_key_file = state
                .borrow()
                .downloaded
                .as_ref()
                .is_some_and(|downloaded| {
                    key_files
                        .iter()
                        .any(|key| downloaded.iter().any(|d| d == key))
                });
            if has_key_file {
                return Ok(());
            }
            match primary_failure {
                Some(error) => Err(FetchFailure::Other(error)),
                None => Ok(()),
            }
        }
        Err(sidecar_error) => Err(FetchFailure::Other(
            primary_failure.unwrap_or(sidecar_error),
        )),
    }
}

/// Fetch results from the controller pod with the progress-aware retry loop.
///
/// Ports `_completion_fetch.fetch_results_with_retry`. Uses the installed
/// client cache for the job, re-resolving the client on every attempt: the
/// cache is bounded, so a long fetch loop can have its client evicted by
/// another job's tick, and an evicted client would otherwise poison every
/// later attempt.
///
/// `dest_dir`, when absent, is derived from `body`'s epoch key; passing both
/// as `None` is a programmer error (the Python `ValueError`), surfaced as
/// [`HandlerError::Unexpected`] — kopf retries a non-kopf exception with the
/// default backoff rather than terminalizing the CR.
///
/// # Errors
///
/// [`HandlerError::Unexpected`] when the arguments cannot derive a run
/// directory or the engine never installed the client cache (a startup
/// wiring bug, loud on purpose). Fetch failures themselves never raise: they
/// return inside the [`ControllerFetchResult`].
pub async fn fetch_results_with_retry(
    ctx: &HandlerContext,
    controller_host: &str,
    namespace: &str,
    job_id: &str,
    body: Option<&Value>,
    dest_dir: Option<&Path>,
    key_names: &KeyExportNames,
) -> Result<ControllerFetchResult, HandlerError> {
    // `str(body_uid) if body_uid is not None`, then `job_key`'s truthiness
    // gate: an empty-string UID is absent (`ns/job`, not `ns/job@`), and a
    // non-string UID renders the way Python's `str()` renders it.
    let uid = body
        .and_then(|body| body.get("metadata"))
        .and_then(|metadata| metadata.get("uid"))
        .filter(|uid| !uid.is_null())
        .map(value_str)
        .filter(|uid| !uid.is_empty());
    let key = CancellationRegistry::job_key(namespace, job_id, uid.as_deref());
    let cancellation = ctx.cancellation().subscribe(&key);

    let dest_dir = match dest_dir {
        Some(dest_dir) => dest_dir.to_path_buf(),
        None => {
            let Some(body) = body else {
                return Err(HandlerError::unexpected(format!(
                    "fetch_results_with_retry({namespace}/{job_id}): need either \
                     dest_dir or body to derive the epoch-keyed run directory"
                )));
            };
            let epoch = epoch_key_from_body(body).map_err(HandlerError::unexpected)?;
            run_dir(ctx.results_dir(), namespace, job_id, &epoch)
        }
    };

    let Some(clients) = fetch_clients() else {
        return Err(HandlerError::unexpected(
            "operator::http progress client cache is not installed; \
             the completion results fetch cannot run",
        ));
    };

    let results = &ctx.config().results;
    let settings = FetchRetrySettings {
        initial_delay_seconds: results.retry_delay,
        max_delay_seconds: results.retry_max_delay_seconds,
        backoff_multiplier: results.retry_backoff_multiplier,
        stagnation_limit: u32::try_from(results.max_retries).unwrap_or(0).max(1),
    };
    let state = Rc::new(RefCell::new(FetchState::default()));
    let key_names = key_names.clone();

    // `_fetch_once`: re-resolve the client on every attempt (revive-on-evict)
    // and always release the lease, exactly the Python closure's try/finally.
    let fetch_once = {
        let state = Rc::clone(&state);
        let key = key.clone();
        let dest_dir = dest_dir.clone();
        let cancellation = cancellation.clone();
        let clients = Rc::clone(&clients);
        let ctx = ctx.clone();
        let controller_host = controller_host.to_owned();
        move || {
            let state = Rc::clone(&state);
            let key = key.clone();
            let dest_dir = dest_dir.clone();
            let cancellation = cancellation.clone();
            let clients = Rc::clone(&clients);
            let ctx = ctx.clone();
            let controller_host = controller_host.clone();
            let key_names = key_names.clone();
            async move {
                let client = clients.acquire(&key).await;
                // The Python closure's `try/finally`: the per-attempt lease is
                // released even when the attempt unwinds, or the bounded cache
                // can never evict the entry.
                let result = std::panic::AssertUnwindSafe(fetch_once_into_state(
                    &ctx,
                    &clients,
                    &key,
                    &controller_host,
                    &dest_dir,
                    &client,
                    &state,
                    &key_names.names(),
                    Some(cancellation),
                ))
                .catch_unwind()
                .await;
                clients.release(&key).await;
                match result {
                    Ok(result) => result,
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            }
        }
    };

    let is_cancelled = {
        let cancellation = ctx.cancellation_handle();
        let key = key.clone();
        move || cancellation.is_requested(&key)
    };
    Ok(run_fetch_loop_safely(
        ctx.clock(),
        fetch_once,
        &dest_dir,
        job_id,
        &settings,
        &is_cancelled,
        &state,
        Some(cancellation),
        &random_jitter_draw,
    )
    .await)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::config::OperatorConfig;
    use crate::operator::engine::clock::EngineClock;
    use crate::operator::engine::error::HandlerError;
    use crate::operator::engine::fetch_client::{
        FetchErrorKind, ResultsList, install_fetch_clients, uninstall_fetch_clients,
    };
    use crate::operator::handlers::context::HandlerContext;
    use crate::operator::handlers::reconcile::results_flags::DEFAULT_KEY_EXPORT_NAMES;
    use crate::operator::http::client_cache::ClientCache;
    use crate::operator::objects::environment::ManifestEnvironment;
    use aiperf_core::clock::Clock;
    use serde_json::{Value, json};
    use std::cell::{Cell, RefCell};
    use std::collections::{BTreeMap, VecDeque};
    use std::path::PathBuf;
    use std::pin::Pin;
    use std::sync::Arc;

    // -- Clock scaffolding -------------------------------------------------

    /// A virtual clock whose sleeps resolve instantly and record their
    /// durations, so the backoff sequence is directly assertable.
    struct TestClock {
        now: Cell<i64>,
        sleeps: RefCell<Vec<i64>>,
        park: bool,
    }

    impl aiperf_core::clock::Clock for TestClock {
        fn now_ns(&self) -> i64 {
            self.now.get()
        }

        fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            self.sleeps.borrow_mut().push(duration_ns);
            if self.park {
                Box::pin(std::future::pending())
            } else {
                Box::pin(std::future::ready(()))
            }
        }

        fn is_virtual(&self) -> bool {
            true
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    fn test_clock(park: bool) -> (EngineClock, Rc<TestClock>) {
        let clock = Rc::new(TestClock {
            now: Cell::new(0),
            sleeps: RefCell::new(Vec::new()),
            park,
        });
        let anchor = clock
            .capture_utc_anchor(Some(1_700_000_000_000_000_000), 0)
            .expect("anchor");
        (EngineClock::new(clock.clone(), anchor), clock)
    }

    fn settings(initial: f64) -> FetchRetrySettings {
        FetchRetrySettings {
            initial_delay_seconds: initial,
            max_delay_seconds: 30.0,
            backoff_multiplier: 2.0,
            stagnation_limit: completion_retry::NO_PROGRESS_STAGNATION_LIMIT,
        }
    }

    fn ok_result() -> ControllerFetchResult {
        ControllerFetchResult {
            metrics: Some(json!({"some": "metric"})),
            downloaded: vec!["profile_export_aiperf.json".to_owned()],
            checkpoints: Vec::new(),
            error: String::new(),
        }
    }

    fn incomplete() -> FetchFailure {
        FetchFailure::Incomplete(IncompleteResults {
            metrics: None,
            downloaded: Vec::new(),
            checkpoints: Vec::new(),
        })
    }

    // -- snapshot_bytes --------------------------------------------------------

    #[test]
    fn snapshot_bytes_counts_nested_files_and_tolerates_gaps() {
        assert_eq!(snapshot_bytes(Path::new("/definitely/missing")), 0);
        let dir = tempfile::tempdir().expect("tempdir");
        assert_eq!(snapshot_bytes(dir.path()), 0);
        std::fs::write(dir.path().join("a.txt"), b"hello").expect("write");
        let sub = dir.path().join("sub");
        std::fs::create_dir_all(sub.join("deeper")).expect("mkdir");
        std::fs::write(sub.join("b.txt"), b"defgh").expect("write");
        std::fs::write(sub.join("deeper").join("c.bin"), b"ZZ").expect("write");
        assert_eq!(snapshot_bytes(dir.path()), 5 + 5 + 2);
        // A dangling symlink is skipped (the `if let Ok(metadata)` arm is the
        // vanishing-file tolerance the Python stat-race comment documents).
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.path().join("gone"), dir.path().join("dangling"))
                .expect("symlink");
            assert_eq!(snapshot_bytes(dir.path()), 5 + 5 + 2);
        }
    }

    #[tokio::test]
    async fn the_byte_count_snapshot_runs_off_the_engine_loop() {
        // The engine drives handlers on a single-threaded LocalSet; the
        // retry loop's byte-count walk takes the blocking pool, so it must be
        // drivable from a LocalSet without blocking its thread.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("a.bin"), [b'x'; 7]).expect("write");
        let counted = tokio::task::LocalSet::new()
            .run_until(snapshot_bytes_off_loop(dir.path()))
            .await
            .expect("snapshot");
        assert_eq!(counted, 7);
    }

    // -- split_downloaded / merge_downloaded -------------------------------------

    #[test]
    fn split_downloaded_partitions_on_the_checkpoints_prefix() {
        let checkpoint = format!(
            "{}/c1.json",
            aiperf_results::results_layout::CHECKPOINTS_DIR_NAME
        );
        assert_eq!(split_downloaded(None), (vec![], vec![]));
        assert_eq!(split_downloaded(Some(&[])), (vec![], vec![]));
        let (final_files, checkpoints) = split_downloaded(Some(&[
            checkpoint.clone(),
            "profile_export_aiperf.json".to_owned(),
        ]));
        assert_eq!(final_files, ["profile_export_aiperf.json"]);
        assert_eq!(checkpoints, [checkpoint]);
        let (final_files, checkpoints) =
            split_downloaded(Some(&["a.json".to_owned(), "b.csv".to_owned()]));
        assert_eq!(final_files, ["a.json", "b.csv"]);
        assert!(checkpoints.is_empty());
    }

    #[test]
    fn merge_downloaded_follows_the_truthiness_edges() {
        let current = vec!["a".to_owned(), "b".to_owned()];
        // Absent or empty `new` leaves current untouched.
        assert_eq!(merge_downloaded(Some(&current), &[]), Some(current.clone()));
        assert_eq!(merge_downloaded(None, &[]), None);
        // Absent or empty `current` yields a copy of `new`.
        let new = ["x".to_owned(), "y".to_owned()];
        assert_eq!(merge_downloaded(None, &new), Some(new.to_vec()));
        assert_eq!(
            merge_downloaded(Some(&Vec::new()), &new),
            Some(new.to_vec())
        );
        // Otherwise the sorted set union.
        assert_eq!(
            merge_downloaded(
                Some(&["b".to_owned(), "c".to_owned()]),
                &["a".to_owned(), "d".to_owned()]
            ),
            Some(vec![
                "a".to_owned(),
                "b".to_owned(),
                "c".to_owned(),
                "d".to_owned()
            ])
        );
        assert_eq!(
            merge_downloaded(
                Some(&["a".to_owned(), "b".to_owned()]),
                &["b".to_owned(), "c".to_owned()]
            ),
            Some(vec!["a".to_owned(), "b".to_owned(), "c".to_owned()])
        );
    }

    // -- await_or_cancel ---------------------------------------------------------

    #[tokio::test]
    async fn await_or_cancel_prefers_a_completed_operation_over_an_armed_flag() {
        // `asyncio.wait(FIRST_COMPLETED)` checks the operation first: when
        // both finish in the same pass the value wins over the cancellation.
        // An unbiased `select!` (or a flag pre-check that never polls the
        // operation) could report Cancelled here.
        let registry =
            Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(10));
        let mut receiver = registry.subscribe("ns/job");
        registry.request("ns/job");
        let result = await_or_cancel(std::future::ready(41), Some(&mut receiver)).await;
        assert_eq!(result, Ok(41));
    }

    #[tokio::test]
    async fn await_or_cancel_cancels_a_pending_operation_on_an_armed_flag() {
        let registry =
            Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(10));
        let mut receiver = registry.subscribe("ns/job");
        registry.request("ns/job");
        let result = await_or_cancel(std::future::pending::<()>(), Some(&mut receiver)).await;
        assert_eq!(result, Err(FetchFailure::Cancelled));
    }

    // -- IncompleteResults::into_fetch_result -------------------------------------

    #[test]
    fn incomplete_results_error_phrasing_follows_the_partial_shape() {
        let out = IncompleteResults::default().into_fetch_result("ns/job");
        assert_eq!(out.error, "Failed to fetch results");
        assert_eq!(out.metrics, None);
        assert!(out.downloaded.is_empty());

        let out = IncompleteResults {
            metrics: None,
            downloaded: vec!["a.json".to_owned()],
            checkpoints: vec!["checkpoints/c1".to_owned()],
        }
        .into_fetch_result("ns/job");
        assert_eq!(out.error, "Failed to fetch metrics (files downloaded)");
        assert_eq!(out.checkpoints, ["checkpoints/c1"]);

        let out = IncompleteResults {
            metrics: Some(json!({"k": "v"})),
            downloaded: vec![],
            checkpoints: vec![],
        }
        .into_fetch_result("ns/job");
        assert_eq!(
            out.error,
            "Failed to download result files (metrics fetched)"
        );

        let out = IncompleteResults {
            metrics: Some(json!({"k": "v"})),
            downloaded: vec!["a.json".to_owned()],
            checkpoints: vec!["checkpoints/c1".to_owned()],
        }
        .into_fetch_result("ns/job");
        assert_eq!(out.error, "");

        // An empty-but-present metrics mapping counts as no metrics
        // (Python truthiness).
        let out = IncompleteResults {
            metrics: Some(json!({})),
            downloaded: vec!["a.json".to_owned()],
            checkpoints: vec![],
        }
        .into_fetch_result("ns/job");
        assert_eq!(out.error, "Failed to fetch metrics (files downloaded)");
    }

    // -- fetch_with_progress_aware_retry ---------------------------------------------

    #[tokio::test]
    async fn retry_loop_succeeds_on_the_first_attempt() {
        let (clock, test_clock) = test_clock(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let attempts = Cell::new(0);
        let result = fetch_with_progress_aware_retry(
            &clock,
            || {
                attempts.set(attempts.get() + 1);
                std::future::ready(Ok(ok_result()))
            },
            dir.path(),
            "d",
            None,
            None,
            &settings(0.1),
            &|| 1.0,
        )
        .await
        .expect("success");
        assert_eq!(result, ok_result());
        assert_eq!(attempts.get(), 1);
        assert!(test_clock.sleeps.borrow().is_empty());
    }

    #[tokio::test]
    async fn retry_loop_continues_while_the_byte_count_grows() {
        let (clock, _test_clock) = test_clock(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let attempts = Cell::new(0);
        let dest = dir.path().to_path_buf();
        let result = fetch_with_progress_aware_retry(
            &clock,
            || {
                let n = attempts.get() + 1;
                attempts.set(n);
                let dest = dest.clone();
                async move {
                    match n {
                        1 => {
                            std::fs::write(dest.join("a.bin"), [b'x'; 10]).expect("write");
                            Err(incomplete())
                        }
                        2 => {
                            std::fs::write(dest.join("b.bin"), [b'y'; 20]).expect("write");
                            Err(incomplete())
                        }
                        _ => Ok(ok_result()),
                    }
                }
            },
            dir.path(),
            "d",
            None,
            None,
            &settings(0.1),
            &|| 1.0,
        )
        .await
        .expect("success");
        assert_eq!(result, ok_result());
        assert_eq!(attempts.get(), 3);
    }

    #[tokio::test]
    async fn retry_loop_stalls_on_consecutive_no_growth_attempts() {
        let (clock, _test_clock) = test_clock(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let attempts = Cell::new(0);
        let failure = fetch_with_progress_aware_retry(
            &clock,
            || {
                attempts.set(attempts.get() + 1);
                std::future::ready(Err(incomplete()))
            },
            dir.path(),
            "d",
            None,
            None,
            &FetchRetrySettings {
                stagnation_limit: 3,
                ..settings(0.1)
            },
            &|| 1.0,
        )
        .await
        .expect_err("stalled");
        assert_eq!(failure, incomplete());
        assert_eq!(attempts.get(), 3, "three consecutive no-growth attempts");
    }

    #[tokio::test]
    async fn retry_loop_cancellation_before_the_first_attempt_runs_one_final_fetch() {
        let (clock, _test_clock) = test_clock(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let attempts = Cell::new(0);
        let result = fetch_with_progress_aware_retry(
            &clock,
            || {
                attempts.set(attempts.get() + 1);
                std::future::ready(Ok(ok_result()))
            },
            dir.path(),
            "d",
            Some(&|| true),
            None,
            &settings(0.1),
            &|| 1.0,
        )
        .await
        .expect("the final fetch returns as-is");
        assert_eq!(result, ok_result());
        assert_eq!(attempts.get(), 1);
    }

    #[tokio::test]
    async fn retry_loop_cancellation_between_attempts_runs_the_final_fetch() {
        let (clock, _test_clock) = test_clock(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let attempts = Cell::new(0);
        let cancelled = Cell::new(false);
        let result = fetch_with_progress_aware_retry(
            &clock,
            || {
                let n = attempts.get() + 1;
                attempts.set(n);
                if n == 1 {
                    cancelled.set(true);
                    return std::future::ready(Err(incomplete()));
                }
                std::future::ready(Ok(ok_result()))
            },
            dir.path(),
            "d",
            Some(&|| cancelled.get()),
            None,
            &settings(0.1),
            &|| 1.0,
        )
        .await
        .expect("the final fetch returns as-is");
        assert_eq!(result, ok_result());
        assert_eq!(attempts.get(), 2);
    }

    #[tokio::test]
    async fn retry_loop_sleeps_the_backoff_sequence() {
        let (clock, test_clock) = test_clock(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let attempts = Cell::new(0);
        let dest = dir.path().to_path_buf();
        let result = fetch_with_progress_aware_retry(
            &clock,
            || {
                let n = attempts.get() + 1;
                attempts.set(n);
                let dest = dest.clone();
                async move {
                    if n < 3 {
                        std::fs::write(dest.join(format!("f{n}.bin")), [b'x'; 10]).expect("write");
                        return Err(incomplete());
                    }
                    Ok(ok_result())
                }
            },
            dir.path(),
            "d",
            None,
            None,
            &FetchRetrySettings {
                initial_delay_seconds: 1.0,
                max_delay_seconds: 4.0,
                backoff_multiplier: 2.0,
                stagnation_limit: 5,
            },
            &|| 0.5,
        )
        .await
        .expect("success");
        assert_eq!(result, ok_result());
        let sleeps: Vec<f64> = test_clock
            .sleeps
            .borrow()
            .iter()
            .map(|ns| *ns as f64 / 1e9)
            .collect();
        assert_eq!(sleeps, [1.0, 2.0]);
    }

    #[tokio::test]
    async fn retry_loop_cancellation_wins_the_backoff_sleep() {
        let (clock, test_clock) = test_clock(true);
        let dir = tempfile::tempdir().expect("tempdir");
        let registry =
            Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(10));
        let receiver = registry.subscribe("ns/job");
        let result = tokio::task::LocalSet::new()
            .run_until({
                let registry = Rc::clone(&registry);
                async move {
                    let handle = tokio::task::spawn_local({
                        let registry = Rc::clone(&registry);
                        async move {
                            fetch_with_progress_aware_retry(
                                &clock,
                                || std::future::ready(Err(incomplete())),
                                dir.path(),
                                "d",
                                Some(&|| registry.is_requested("ns/job")),
                                Some(receiver),
                                &settings(30.0),
                                &|| 1.0,
                            )
                            .await
                        }
                    });
                    // Let the loop reach the parked backoff sleep, then arm the
                    // flag. The byte-count snapshot hops through the blocking
                    // pool, and that cross-thread wake only drains into this
                    // LocalSet when its queue empties — spin-yielding would
                    // starve it, so wait on a real timer instead.
                    let wait_clock =
                        crate::operator::engine::clock::EngineClock::real().expect("clock anchors");
                    while test_clock.sleeps.borrow().is_empty() {
                        wait_clock.sleep(Duration::from_millis(1)).await;
                    }
                    registry.request("ns/job");
                    handle.await.expect("join")
                }
            })
            .await;
        assert_eq!(result, Err(FetchFailure::Cancelled));
    }

    // -- run_fetch_loop_safely ---------------------------------------------------

    fn state(
        metrics: Option<Value>,
        downloaded: Option<Vec<String>>,
        checkpoints: Option<Vec<String>>,
    ) -> Rc<RefCell<FetchState>> {
        Rc::new(RefCell::new(FetchState {
            metrics,
            downloaded,
            checkpoints,
        }))
    }

    #[tokio::test]
    async fn run_fetch_loop_safely_passes_success_through() {
        let (clock, _) = test_clock(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let out = run_fetch_loop_safely(
            &clock,
            || std::future::ready(Ok(ok_result())),
            dir.path(),
            "ns/job",
            &settings(0.1),
            &|| false,
            &state(None, None, None),
            None,
            &|| 1.0,
        )
        .await;
        assert_eq!(out, ok_result());
    }

    #[tokio::test]
    async fn run_fetch_loop_safely_converts_incomplete_stalls() {
        let (clock, _) = test_clock(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let out = run_fetch_loop_safely(
            &clock,
            || {
                std::future::ready(Err(FetchFailure::Incomplete(IncompleteResults {
                    metrics: Some(json!({"x": 1})),
                    downloaded: Vec::new(),
                    checkpoints: Vec::new(),
                })))
            },
            dir.path(),
            "ns/job",
            &FetchRetrySettings {
                stagnation_limit: 2,
                ..settings(0.1)
            },
            &|| false,
            &state(None, None, None),
            None,
            &|| 1.0,
        )
        .await;
        assert_eq!(
            out.error,
            "Failed to download result files (metrics fetched)"
        );
        assert_eq!(out.metrics, Some(json!({"x": 1})));
    }

    #[tokio::test]
    async fn run_fetch_loop_safely_returns_partial_state_on_failure() {
        let (clock, _) = test_clock(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let out = run_fetch_loop_safely(
            &clock,
            || {
                std::future::ready(Err(FetchFailure::Other(FetchError::other(
                    "connection refused",
                ))))
            },
            dir.path(),
            "ns/job",
            &FetchRetrySettings {
                stagnation_limit: 2,
                ..settings(0.1)
            },
            &|| false,
            &state(
                Some(json!({"k": "v"})),
                Some(vec!["a.json".to_owned()]),
                Some(vec!["c1".to_owned()]),
            ),
            None,
            &|| 1.0,
        )
        .await;
        assert_eq!(out.error, "Failed to fetch results: connection refused");
        assert_eq!(out.metrics, Some(json!({"k": "v"})));
        assert_eq!(out.downloaded, ["a.json"]);
        assert_eq!(out.checkpoints, ["c1"]);
    }

    #[tokio::test]
    async fn run_fetch_loop_safely_cancellation_returns_partial_state() {
        let (clock, test_clock) = test_clock(true);
        let dir = tempfile::tempdir().expect("tempdir");
        let registry =
            Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(10));
        let receiver = registry.subscribe("ns/job");
        let out = tokio::task::LocalSet::new()
            .run_until(async move {
                let state = state(
                    Some(json!({"kept": 1})),
                    Some(vec!["partial.json".to_owned()]),
                    None,
                );
                let handle = tokio::task::spawn_local({
                    let state = Rc::clone(&state);
                    let registry = Rc::clone(&registry);
                    async move {
                        run_fetch_loop_safely(
                            &clock,
                            || std::future::ready(Err(incomplete())),
                            dir.path(),
                            "ns/job",
                            &FetchRetrySettings {
                                stagnation_limit: 5,
                                ..settings(30.0)
                            },
                            &|| registry.is_requested("ns/job"),
                            &state,
                            Some(receiver),
                            &|| 1.0,
                        )
                        .await
                    }
                });
                // Reach the parked backoff sleep before arming the flag (the
                // blocking-pool snapshot hop only drains into this LocalSet
                // when its queue empties, so wait on a real timer).
                let wait_clock =
                    crate::operator::engine::clock::EngineClock::real().expect("clock anchors");
                while test_clock.sleeps.borrow().is_empty() {
                    wait_clock.sleep(Duration::from_millis(1)).await;
                }
                registry.request("ns/job");
                handle.await.expect("join")
            })
            .await;
        assert_eq!(out.error, "Cancelled by CR deletion");
        assert_eq!(out.metrics, Some(json!({"kept": 1})));
        assert_eq!(out.downloaded, ["partial.json"]);
    }

    // -- Client-cache-backed fetch tests --------------------------------------
    // (the client-lifetime half of the Python suite)

    /// A scripted results-fetch client.
    struct FakeClient {
        metrics: RefCell<VecDeque<Result<Option<Value>, FetchError>>>,
        downloads: RefCell<VecDeque<Result<Vec<String>, FetchError>>>,
        metrics_calls: Cell<usize>,
        download_calls: Cell<usize>,
        /// When set, download_all_results parks until this fires, then hangs.
        download_gate: Option<Rc<tokio::sync::Notify>>,
        /// Write the returned files into dest_dir (the pipeline reads them).
        write_files: bool,
        /// The download response once the scripted queue runs dry.
        download_default: Option<Vec<String>>,
        /// When set, get_metrics panics mid-poll (the try/finally lease test).
        panic_on_metrics: bool,
    }

    impl FakeClient {
        fn new() -> Self {
            Self {
                metrics: RefCell::new(VecDeque::new()),
                downloads: RefCell::new(VecDeque::new()),
                metrics_calls: Cell::new(0),
                download_calls: Cell::new(0),
                download_gate: None,
                write_files: false,
                download_default: None,
                panic_on_metrics: false,
            }
        }
    }

    impl ResultsFetchClient for FakeClient {
        fn send_shutdown<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<bool, FetchError>> + 'a>> {
            Box::pin(async move { Ok(true) })
        }

        fn get_results_list<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<ResultsList, FetchError>> + 'a>> {
            Box::pin(async move { Ok(None) })
        }

        fn get_metrics<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<Option<Value>, FetchError>> + 'a>> {
            self.metrics_calls.set(self.metrics_calls.get() + 1);
            if self.panic_on_metrics {
                return Box::pin(async move { panic!("scripted metrics panic") });
            }
            let scripted = self
                .metrics
                .borrow_mut()
                .pop_front()
                .unwrap_or(Ok(Some(json!({"metrics": {"k": "v"}}))));
            Box::pin(async move { scripted })
        }

        fn download_all_results<'a>(
            &'a self,
            _host: &'a str,
            dest_dir: &'a Path,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, FetchError>> + 'a>> {
            self.download_calls.set(self.download_calls.get() + 1);
            let scripted = self
                .downloads
                .borrow_mut()
                .pop_front()
                .or_else(|| self.download_default.clone().map(Ok))
                .unwrap_or(Ok(vec!["profile_export_aiperf.json".to_owned()]));
            let gate = self.download_gate.clone();
            let write_files = self.write_files;
            let dest_dir = dest_dir.to_path_buf();
            Box::pin(async move {
                if let Some(gate) = gate {
                    gate.notified().await;
                    std::future::pending::<()>().await;
                }
                let names = scripted?;
                if write_files {
                    std::fs::create_dir_all(&dest_dir).expect("mkdir");
                    for name in &names {
                        std::fs::write(dest_dir.join(name), b"{}").expect("write");
                    }
                }
                Ok(names)
            })
        }

        fn get_progress<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<Value, FetchError>> + 'a>> {
            Box::pin(async move { Ok(json!({"phases": {}})) })
        }
    }

    /// A scripted client cache: hands out the queued clients in order, then
    /// the last one forever.
    struct FakeClients {
        handout: RefCell<Vec<Rc<FakeClient>>>,
        fallback: Rc<FakeClient>,
        sidecar: Rc<FakeClient>,
        acquires: Cell<usize>,
        releases: RefCell<Vec<String>>,
        sidecar_calls: Cell<usize>,
    }

    impl FakeClients {
        fn new(handout: Vec<Rc<FakeClient>>) -> Self {
            let fallback = handout
                .last()
                .cloned()
                .unwrap_or_else(|| Rc::new(FakeClient::new()));
            Self {
                handout: RefCell::new(handout),
                fallback,
                sidecar: Rc::new(FakeClient::new()),
                acquires: Cell::new(0),
                releases: RefCell::new(Vec::new()),
                sidecar_calls: Cell::new(0),
            }
        }

        /// A cache whose sidecar client is scripted independently of the
        /// primary, for the primary-unreachable / sidecar-healthy case.
        fn with_sidecar(handout: Vec<Rc<FakeClient>>, sidecar: Rc<FakeClient>) -> Self {
            Self {
                sidecar,
                ..Self::new(handout)
            }
        }
    }

    impl ResultsFetchClients for FakeClients {
        fn acquire<'a>(
            &'a self,
            _key: &'a str,
        ) -> Pin<Box<dyn Future<Output = Rc<dyn ResultsFetchClient>> + 'a>> {
            self.acquires.set(self.acquires.get() + 1);
            let client: Rc<dyn ResultsFetchClient> = self
                .handout
                .borrow_mut()
                .pop()
                .unwrap_or_else(|| self.fallback.clone());
            Box::pin(async move { client })
        }

        fn release<'a>(&'a self, key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
            self.releases.borrow_mut().push(key.to_owned());
            Box::pin(async {})
        }

        fn sidecar_client(&self) -> Rc<dyn ResultsFetchClient> {
            self.sidecar_calls.set(self.sidecar_calls.get() + 1);
            self.sidecar.clone()
        }

        fn close<'a>(&'a self, _key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
            Box::pin(async {})
        }
    }

    /// A context over a tempdir results root with an inert client.
    fn test_ctx() -> (HandlerContext, tempfile::TempDir) {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        test_ctx_with(ManifestEnvironment::default(), None)
    }

    fn test_ctx_with(
        manifest: ManifestEnvironment,
        missing_dir: Option<&str>,
    ) -> (HandlerContext, tempfile::TempDir) {
        let root = tempfile::tempdir().expect("tempdir");
        let index = crate::runs_index::RunsIndex::open(&root.path().join("index.sqlite"))
            .expect("open index");
        let (clock, _) = test_clock(false);
        let client =
            kube::Client::try_from(kube::Config::new("http://127.0.0.1:1".parse().unwrap()))
                .expect("inert client");
        let results_dir = match missing_dir {
            Some(missing) => root.path().join(missing),
            None => root.path().to_owned(),
        };
        (
            HandlerContext::new(
                client,
                clock,
                Arc::new(OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
                Arc::new(manifest),
                results_dir,
                Arc::new(index),
                Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
                Some(PathBuf::from("/unused/native-aiperf")),
            ),
            root,
        )
    }

    const KEY_FILES: [&str; 2] = ["profile_export_aiperf.json", "profile_export_aiperf.csv"];

    #[tokio::test]
    async fn fetch_once_cancelled_at_start_returns_the_cancelled_result() {
        let (ctx, _root) = test_ctx();
        let clients: Rc<dyn ResultsFetchClients> = Rc::new(FakeClients::new(vec![]));
        let client = Rc::new(FakeClient::new());
        let client_trait: Rc<dyn ResultsFetchClient> = client.clone();
        ctx.cancellation().request("ns/job");
        let out = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "host",
            Path::new("/tmp"),
            &client_trait,
            &state(None, None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect("cancelled result, not an error");
        assert_eq!(out.error, "Cancelled by CR deletion");
        assert_eq!(client.metrics_calls.get(), 0);
        assert_eq!(client.download_calls.get(), 0);
    }

    #[tokio::test]
    async fn fetch_once_keeps_metrics_when_cancellation_lands_mid_metrics() {
        let (ctx, _root) = test_ctx();
        let clients: Rc<dyn ResultsFetchClients> = Rc::new(FakeClients::new(vec![]));
        let client = Rc::new(FakeClient::new());
        client
            .metrics
            .borrow_mut()
            .push_back(Ok(Some(json!({"kept": 1}))));
        // Arm the cancellation the moment get_metrics returns: the fetch
        // races the operation against the watch and the post-metrics check
        // raises before the download.
        let registry = ctx.cancellation_handle();
        let receiver = registry.subscribe("ns/job");
        let shared = state(None, None, None);
        let (cancel_key, cancel_registry) = ("ns/job", registry.clone());
        let arm = {
            let registry = cancel_registry.clone();
            move || registry.request(cancel_key)
        };
        let _ = arm;
        // Wrap the client so its metrics call arms the flag.
        struct ArmingClient {
            inner: Rc<FakeClient>,
            registry: Rc<crate::operator::engine::cancellation::CancellationRegistry>,
        }
        impl ResultsFetchClient for ArmingClient {
            fn get_metrics<'a>(
                &'a self,
                host: &'a str,
            ) -> Pin<Box<dyn Future<Output = Result<Option<Value>, FetchError>> + 'a>> {
                Box::pin(async move {
                    let result = self.inner.get_metrics(host).await;
                    self.registry.request("ns/job");
                    result
                })
            }
            fn get_results_list<'a>(
                &'a self,
                host: &'a str,
            ) -> Pin<Box<dyn Future<Output = Result<ResultsList, FetchError>> + 'a>> {
                Box::pin(async move { self.inner.get_results_list(host).await })
            }
            fn download_all_results<'a>(
                &'a self,
                host: &'a str,
                dest_dir: &'a Path,
            ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, FetchError>> + 'a>> {
                Box::pin(async move { self.inner.download_all_results(host, dest_dir).await })
            }
            fn get_progress<'a>(
                &'a self,
                host: &'a str,
            ) -> Pin<Box<dyn Future<Output = Result<Value, FetchError>> + 'a>> {
                Box::pin(async move { self.inner.get_progress(host).await })
            }

            fn send_shutdown<'a>(
                &'a self,
                host: &'a str,
            ) -> Pin<Box<dyn Future<Output = Result<bool, FetchError>> + 'a>> {
                Box::pin(async move { self.inner.send_shutdown(host).await })
            }
        }
        let arming: Rc<dyn ResultsFetchClient> = Rc::new(ArmingClient {
            inner: client.clone(),
            registry: cancel_registry,
        });
        let failure = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "host",
            Path::new("/tmp"),
            &arming,
            &shared,
            &KEY_FILES,
            Some(receiver),
        )
        .await
        .expect_err("cancelled mid-attempt");
        assert_eq!(failure, FetchFailure::Cancelled);
        assert_eq!(shared.borrow().metrics, Some(json!({"kept": 1})));
        assert_eq!(client.download_calls.get(), 0);
    }

    #[tokio::test]
    async fn fetch_once_skips_metrics_when_already_fetched() {
        let (ctx, _root) = test_ctx();
        let clients: Rc<dyn ResultsFetchClients> = Rc::new(FakeClients::new(vec![]));
        let client = Rc::new(FakeClient::new());
        let client_trait: Rc<dyn ResultsFetchClient> = client.clone();
        let out = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "host",
            Path::new("/tmp"),
            &client_trait,
            &state(Some(json!({"already": "have"})), None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect("key file present");
        assert_eq!(client.metrics_calls.get(), 0);
        assert_eq!(out.metrics, Some(json!({"already": "have"})));
        assert_eq!(out.downloaded, ["profile_export_aiperf.json"]);
        assert_eq!(out.error, "");
    }

    #[tokio::test]
    async fn fetch_once_downloads_without_key_files_raise_incomplete() {
        // Colliding ports: the sidecar branch short-circuits (the Python
        // test pins RESULTS_SIDECAR == API_SERVICE for the same reason).
        let (ctx, _root) = test_ctx_with(
            ManifestEnvironment {
                ports: crate::operator::objects::environment::PortSettings {
                    api_service: 1234,
                    results_sidecar: 1234,
                },
                ..ManifestEnvironment::default()
            },
            None,
        );
        let clients: Rc<dyn ResultsFetchClients> = Rc::new(FakeClients::new(vec![]));
        let client = Rc::new(FakeClient::new());
        client.downloads.borrow_mut().push_back(Ok(vec![
            format!(
                "{}/c1.json",
                aiperf_results::results_layout::CHECKPOINTS_DIR_NAME
            ),
            "misc.bin".to_owned(),
        ]));
        let client_trait: Rc<dyn ResultsFetchClient> = client.clone();
        let failure = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "host",
            Path::new("/tmp"),
            &client_trait,
            &state(None, None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect_err("incomplete");
        let FetchFailure::Incomplete(incomplete) = failure else {
            panic!("expected incomplete, got {failure:?}");
        };
        assert_eq!(incomplete.metrics, Some(json!({"metrics": {"k": "v"}})));
        assert_eq!(incomplete.downloaded, ["misc.bin"]);
        assert_eq!(
            incomplete.checkpoints,
            [format!(
                "{}/c1.json",
                aiperf_results::results_layout::CHECKPOINTS_DIR_NAME
            )]
        );
    }

    /// A results listing the controller cannot provide must never reach the
    /// fetch loop as a successful empty download: the handler keeps the
    /// unavailable class and reports a failure instead.
    ///
    /// The sidecar is scripted unavailable too, so this pins the case where
    /// neither surface can supply the listing — the one where the failure is
    /// genuinely unrecoverable for this attempt.
    #[tokio::test]
    async fn fetch_once_unavailable_listing_is_a_failure_not_an_empty_success() {
        let (ctx, _root) = test_ctx();
        let sidecar = Rc::new(FakeClient::new());
        sidecar
            .downloads
            .borrow_mut()
            .push_back(Err(FetchError::unavailable("sidecar is gone")));
        let clients: Rc<dyn ResultsFetchClients> =
            Rc::new(FakeClients::with_sidecar(vec![], sidecar));
        let client = Rc::new(FakeClient::new());
        client.downloads.borrow_mut().push_back(Err(FetchError::unavailable(
            "results listing unavailable: GET /api/results/list failed after 3 attempts with status 503",
        )));
        let client_trait: Rc<dyn ResultsFetchClient> = client.clone();
        let failure = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "host",
            Path::new("/tmp"),
            &client_trait,
            &state(None, None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect_err("an unavailable listing is not a successful fetch");
        let FetchFailure::Other(error) = failure else {
            panic!("expected the unavailable class to propagate, got {failure:?}");
        };
        assert_eq!(error.kind, FetchErrorKind::Unavailable);
        assert!(error.message.contains("503"), "{error}");
    }

    /// A controller API outage with a healthy results sidecar is recoverable:
    /// the primary's unavailable listing must not abort the attempt before the
    /// sidecar is asked for the files it still has.
    #[tokio::test]
    async fn fetch_once_falls_back_to_a_healthy_sidecar_when_the_primary_is_unavailable() {
        let (ctx, _root) = test_ctx();
        let sidecar = Rc::new(FakeClient::new());
        sidecar
            .downloads
            .borrow_mut()
            .push_back(Ok(vec!["profile_export_aiperf.json".to_owned()]));
        let clients: Rc<dyn ResultsFetchClients> =
            Rc::new(FakeClients::with_sidecar(vec![], sidecar));
        let client = Rc::new(FakeClient::new());
        client
            .downloads
            .borrow_mut()
            .push_back(Err(FetchError::unavailable("controller API is down")));
        let client_trait: Rc<dyn ResultsFetchClient> = client.clone();
        let out = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "host",
            Path::new("/tmp"),
            &client_trait,
            &state(None, None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect("the sidecar supplied the key export file");
        assert_eq!(out.downloaded, ["profile_export_aiperf.json"]);
        assert_eq!(out.error, "");
    }

    /// A key export in the primary's run-scoped listing does not complete the
    /// operator's harvest: the recursive sidecar still contributes internal
    /// logs, per-phase artifacts, and raw records.
    #[tokio::test]
    async fn fetch_once_supplements_a_key_primary_listing_with_recursive_sidecar_files() {
        let (ctx, _root) = test_ctx();
        let sidecar = Rc::new(FakeClient::new());
        sidecar.downloads.borrow_mut().push_back(Ok(vec![
            "logs/aiperf.log".to_owned(),
            "phases/profiling/profile_export_aiperf.json".to_owned(),
            "raw_records.jsonl".to_owned(),
        ]));
        let clients: Rc<dyn ResultsFetchClients> =
            Rc::new(FakeClients::with_sidecar(vec![], sidecar.clone()));
        let client = Rc::new(FakeClient::new());
        client
            .downloads
            .borrow_mut()
            .push_back(Ok(vec!["profile_export_aiperf.json".to_owned()]));
        let client_trait: Rc<dyn ResultsFetchClient> = client.clone();
        let out = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "host",
            Path::new("/tmp"),
            &client_trait,
            &state(None, None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect("the primary key and recursive sidecar harvest both landed");
        for name in [
            "profile_export_aiperf.json",
            "logs/aiperf.log",
            "phases/profiling/profile_export_aiperf.json",
            "raw_records.jsonl",
        ] {
            assert!(out.downloaded.iter().any(|file| file == name), "{name}");
        }
        assert_eq!(sidecar.download_calls.get(), 1);
        assert_eq!(out.error, "");
    }

    /// The sidecar answering is not itself a recovery: when it does not carry
    /// the required results, the primary's unknown listing is still the honest
    /// failure for this attempt.
    #[tokio::test]
    async fn fetch_once_retains_the_primary_failure_when_the_sidecar_lacks_the_key_files() {
        let (ctx, _root) = test_ctx();
        let sidecar = Rc::new(FakeClient::new());
        sidecar
            .downloads
            .borrow_mut()
            .push_back(Ok(vec!["misc.bin".to_owned()]));
        let clients: Rc<dyn ResultsFetchClients> =
            Rc::new(FakeClients::with_sidecar(vec![], sidecar));
        let client = Rc::new(FakeClient::new());
        client
            .downloads
            .borrow_mut()
            .push_back(Err(FetchError::unavailable("controller API is down")));
        let client_trait: Rc<dyn ResultsFetchClient> = client.clone();
        let failure = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "host",
            Path::new("/tmp"),
            &client_trait,
            &state(None, None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect_err("the sidecar did not supply the key export file");
        let FetchFailure::Other(error) = failure else {
            panic!("expected the unavailable class to be retained, got {failure:?}");
        };
        assert_eq!(error.kind, FetchErrorKind::Unavailable);
        assert!(error.message.contains("controller API is down"), "{error}");
    }

    /// With no separate sidecar port there is nothing to fall back to, so the
    /// unknown listing is reported rather than laundered into an empty success.
    #[tokio::test]
    async fn fetch_once_reports_an_unavailable_primary_when_no_sidecar_port_exists() {
        let (ctx, _root) = test_ctx_with(
            ManifestEnvironment {
                ports: crate::operator::objects::environment::PortSettings {
                    api_service: 1234,
                    results_sidecar: 1234,
                },
                ..ManifestEnvironment::default()
            },
            None,
        );
        let clients: Rc<dyn ResultsFetchClients> = Rc::new(FakeClients::new(vec![]));
        let client = Rc::new(FakeClient::new());
        client
            .downloads
            .borrow_mut()
            .push_back(Err(FetchError::unavailable("controller API is down")));
        let client_trait: Rc<dyn ResultsFetchClient> = client.clone();
        let failure = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "host",
            Path::new("/tmp"),
            &client_trait,
            &state(None, None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect_err("no sidecar exists to recover the listing");
        let FetchFailure::Other(error) = failure else {
            panic!("expected the unavailable class to propagate, got {failure:?}");
        };
        assert_eq!(error.kind, FetchErrorKind::Unavailable);
    }

    // -- Transport-level sidecar fallback -------------------------------------
    //
    // The tests above script `FakeClient` for both services, so they prove the
    // handler's decision but not the wiring: the production adapter
    // (`ClientCache` -> `ProgressClient` -> hyper) and the separate sidecar
    // port are never exercised together. These two run the real adapter over
    // real loopback sockets.

    /// A real loopback HTTP server answering the controller results endpoints.
    ///
    /// `/api/results/list` lists `files`; `/api/results/files/<name>` returns
    /// their bytes. Everything else is a 404.
    struct ResultsServer {
        port: u16,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for ResultsServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl ResultsServer {
        async fn start(files: Vec<(&'static str, &'static [u8])>) -> Self {
            use http_body_util::Full;
            use hyper::body::Bytes;
            use hyper::service::service_fn;
            use hyper_util::rt::TokioIo;

            let files: Arc<Vec<(&'static str, &'static [u8])>> = Arc::new(files);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind loopback");
            let port = listener.local_addr().expect("bound address").port();
            let task = tokio::spawn(async move {
                loop {
                    let Ok((stream, _)) = listener.accept().await else {
                        return;
                    };
                    let files = Arc::clone(&files);
                    tokio::spawn(async move {
                        let service =
                            service_fn(move |request: hyper::Request<hyper::body::Incoming>| {
                                let files = Arc::clone(&files);
                                async move {
                                    let path = request.uri().path().to_owned();
                                    let (status, body): (u16, Vec<u8>) = if path
                                        == "/api/results/list"
                                    {
                                        let listing = json!({
                                            "files": files
                                                .iter()
                                                .map(|(name, bytes)| json!({
                                                    "name": name,
                                                    "size": bytes.len(),
                                                }))
                                                .collect::<Vec<_>>(),
                                        });
                                        (200, serde_json::to_vec(&listing).expect("json"))
                                    } else if let Some(name) =
                                        path.strip_prefix("/api/results/files/")
                                    {
                                        match files.iter().find(|(candidate, _)| *candidate == name)
                                        {
                                            Some((_, bytes)) => (200, bytes.to_vec()),
                                            None => (404, Vec::new()),
                                        }
                                    } else {
                                        (404, Vec::new())
                                    };
                                    Ok::<_, std::convert::Infallible>(
                                        hyper::Response::builder()
                                            .status(status)
                                            .header("content-type", "application/json")
                                            .body(Full::new(Bytes::from(body)))
                                            .expect("response"),
                                    )
                                }
                            });
                        let _ = hyper::server::conn::http1::Builder::new()
                            .serve_connection(TokioIo::new(stream), service)
                            .await;
                    });
                }
            });
            Self { port, task }
        }
    }

    /// A context over a tempdir results root with the given manifest and
    /// config, for the transport tests.
    fn transport_ctx(
        manifest: ManifestEnvironment,
        config: &OperatorConfig,
    ) -> (HandlerContext, tempfile::TempDir) {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let root = tempfile::tempdir().expect("tempdir");
        let index = crate::runs_index::RunsIndex::open(&root.path().join("index.sqlite"))
            .expect("open index");
        let (clock, _) = test_clock(false);
        let client =
            kube::Client::try_from(kube::Config::new("http://127.0.0.1:1".parse().unwrap()))
                .expect("inert client");
        (
            HandlerContext::new(
                client,
                clock,
                Arc::new(config.clone()),
                Arc::new(manifest),
                root.path().to_path_buf(),
                Arc::new(index),
                Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
                Some(PathBuf::from("/unused/native-aiperf")),
            ),
            root,
        )
    }

    /// The resolved config for a transport test: no retries, so an unreachable
    /// primary fails immediately instead of sleeping through a backoff.
    fn transport_config() -> OperatorConfig {
        let mut env = BTreeMap::new();
        env.insert(
            "AIPERF_OPERATOR_PROGRESS_MAX_RETRIES".to_owned(),
            "0".to_owned(),
        );
        env.insert("AIPERF_RESULTS_MAX_RETRIES".to_owned(), "0".to_owned());
        OperatorConfig::from_map(&env).expect("config")
    }

    /// A controller API outage with a healthy results sidecar is recoverable
    /// through the production transport, not only through a scripted fake.
    ///
    /// The primary API port is dead and the sidecar is a real HTTP server on
    /// its own port. The assertion is on the bytes that land on the operator
    /// PVC, which is the thing the run consumes.
    #[tokio::test]
    async fn fetch_once_recovers_from_an_unreachable_primary_over_a_real_sidecar_port() {
        let sidecar = ResultsServer::start(vec![
            ("profile_export_aiperf.json", br#"{"ok": true}"#),
            ("profile_export_aiperf.csv", b"a,b\n1,2\n"),
        ])
        .await;
        let manifest = ManifestEnvironment {
            ports: crate::operator::objects::environment::PortSettings {
                // Nothing listens here: the controller API is blackholed.
                api_service: 1,
                results_sidecar: i64::from(sidecar.port),
            },
            ..ManifestEnvironment::default()
        };
        let config = transport_config();
        let (ctx, root) = transport_ctx(manifest, &config);
        // A REAL clock: the client's request deadline is a clock sleep, and a
        // virtual clock would make every loopback request time out instantly.
        let cache = Rc::new(ClientCache::new(
            EngineClock::real().expect("real clock anchors"),
            &config,
            ctx.manifest(),
        ));
        let clients: Rc<dyn ResultsFetchClients> = cache;
        let primary = clients.acquire("ns/job").await;
        let dest = root.path().join("results");
        std::fs::create_dir_all(&dest).expect("mkdir");

        let out = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "127.0.0.1",
            &dest,
            &primary,
            &state(None, None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect("the healthy sidecar supplied the key export files");

        assert_eq!(out.error, "");
        assert!(
            out.downloaded
                .contains(&"profile_export_aiperf.json".to_owned())
                && out
                    .downloaded
                    .contains(&"profile_export_aiperf.csv".to_owned()),
            "the sidecar's listing is the downloaded set: {:?}",
            out.downloaded
        );
        assert_eq!(
            std::fs::read(dest.join("profile_export_aiperf.json")).expect("landed bytes"),
            br#"{"ok": true}"#,
            "the sidecar's result bytes must land on the operator PVC"
        );
        // `AIPERF_RESULTS_COMPRESS_ON_DISK` is on by default: `.json` exports
        // stay raw and every other file is stored inside a zstd frame.
        let csv = std::fs::read(dest.join("profile_export_aiperf.csv.zst"))
            .expect("the sidecar's non-json result lands zstd-framed");
        assert_eq!(
            zstd::stream::decode_all(&csv[..]).expect("zstd frame"),
            b"a,b\n1,2\n"
        );
    }

    /// The negative control for the transport fallback: a real, reachable
    /// sidecar that carries the wrong files is not a recovery. Its download
    /// lands, and the primary's unknown listing is still the honest failure.
    #[tokio::test]
    async fn a_real_sidecar_without_the_key_files_retains_the_primary_failure() {
        let sidecar = ResultsServer::start(vec![("misc.bin", b"not a result")]).await;
        let manifest = ManifestEnvironment {
            ports: crate::operator::objects::environment::PortSettings {
                api_service: 1,
                results_sidecar: i64::from(sidecar.port),
            },
            ..ManifestEnvironment::default()
        };
        let config = transport_config();
        let (ctx, root) = transport_ctx(manifest, &config);
        // A REAL clock: the client's request deadline is a clock sleep, and a
        // virtual clock would make every loopback request time out instantly.
        let cache = Rc::new(ClientCache::new(
            EngineClock::real().expect("real clock anchors"),
            &config,
            ctx.manifest(),
        ));
        let clients: Rc<dyn ResultsFetchClients> = cache;
        let primary = clients.acquire("ns/job").await;
        let dest = root.path().join("results");
        std::fs::create_dir_all(&dest).expect("mkdir");

        let failure = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "127.0.0.1",
            &dest,
            &primary,
            &state(None, None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect_err("the sidecar did not supply the key export file");
        let FetchFailure::Other(error) = failure else {
            panic!("expected the unavailable class to be retained, got {failure:?}");
        };
        assert_eq!(
            error.kind,
            FetchErrorKind::Unavailable,
            "an unknown primary listing stays unavailable: {error}"
        );
        assert!(
            dest.join("misc.bin.zst").is_file(),
            "the sidecar was consulted and its download landed, so the failure is \
             not a skipped fallback"
        );
        assert!(
            !dest.join("profile_export_aiperf.json").exists(),
            "no key export file may be invented"
        );
    }

    #[tokio::test]
    async fn run_fetch_loop_safely_surfaces_an_unavailable_listing() {
        let (clock, _) = test_clock(false);
        let dir = tempfile::tempdir().expect("tempdir");
        let out = run_fetch_loop_safely(
            &clock,
            || {
                std::future::ready(Err(FetchFailure::Other(FetchError::unavailable(
                    "results listing unavailable: status 503",
                ))))
            },
            dir.path(),
            "ns/job",
            &FetchRetrySettings {
                stagnation_limit: 2,
                ..settings(0.1)
            },
            &|| false,
            &state(None, None, None),
            None,
            &|| 1.0,
        )
        .await;
        assert!(
            out.error.contains("results listing unavailable"),
            "the unavailable listing surfaces as an error, not an empty success: {:?}",
            out.error
        );
        assert!(out.downloaded.is_empty());
    }

    #[tokio::test]
    async fn fetch_once_key_file_without_metrics_succeeds() {
        let (ctx, _root) = test_ctx();
        let clients: Rc<dyn ResultsFetchClients> = Rc::new(FakeClients::new(vec![]));
        let client = Rc::new(FakeClient::new());
        client.metrics.borrow_mut().push_back(Ok(None));
        let client_trait: Rc<dyn ResultsFetchClient> = client.clone();
        let out = fetch_once_into_state(
            &ctx,
            &clients,
            "ns/job",
            "host",
            Path::new("/tmp"),
            &client_trait,
            &state(None, None, None),
            &KEY_FILES,
            None,
        )
        .await
        .expect("key file present");
        assert_eq!(out.metrics, None);
        assert_eq!(out.downloaded, ["profile_export_aiperf.json"]);
        assert_eq!(out.error, "");
    }

    // -- fetch_results_with_retry --------------------------------------------

    #[tokio::test]
    async fn fetch_without_a_provider_or_inputs_fails_loudly() {
        let (ctx, _root) = test_ctx();
        uninstall_fetch_clients();
        // No dest_dir and no body: the derivation error precedes the provider
        // check (the Python ValueError shape).
        let error = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            None,
            None,
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect_err("missing inputs");
        assert!(error.to_string().contains("need either"), "{error}");
        // With a body but no installed provider: the wiring error.
        let body = json!({"metadata": {"creationTimestamp": "2024-04-25T18:22:03Z"}});
        let error = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            Some(&body),
            None,
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect_err("no provider");
        match error {
            HandlerError::Unexpected { .. } => {}
            other => panic!("expected an unexpected (retryable) wiring error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn fetch_derives_dest_dir_from_the_body_epoch() {
        let (ctx, root) = test_ctx();
        let body =
            json!({"metadata": {"uid": "job-uid", "creationTimestamp": "2024-04-25T18:22:03Z"}});
        let epoch = epoch_key_from_body(&body).expect("epoch");
        let expected_dir = run_dir(ctx.results_dir(), "ns", "job", &epoch);
        std::fs::create_dir_all(&expected_dir).expect("mkdir");
        let client = Rc::new(FakeClient::new());
        let clients = Rc::new(FakeClients::new(vec![client.clone()]));
        install_fetch_clients(clients.clone() as Rc<dyn ResultsFetchClients>);
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            Some(&body),
            None,
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("fetched");
        uninstall_fetch_clients();
        assert_eq!(out.error, "");
        assert_eq!(out.downloaded, ["profile_export_aiperf.json"]);
        assert_eq!(client.download_calls.get(), 1);
        assert_eq!(clients.acquires.get(), 1);
        assert_eq!(clients.releases.borrow().as_slice(), ["ns/job@job-uid"]);
        let _ = root;
    }

    #[tokio::test]
    async fn fetch_accepts_resolved_custom_summary_names() {
        let (ctx, root) = test_ctx();
        let names = KeyExportNames::from_export_stem(Some("sweep-e2e")).unwrap();
        let client = Rc::new(FakeClient {
            download_default: Some(vec!["sweep-e2e.json".into()]),
            ..FakeClient::new()
        });
        let clients = Rc::new(FakeClients::new(vec![client.clone()]));
        install_fetch_clients(clients.clone() as Rc<dyn ResultsFetchClients>);
        let out =
            fetch_results_with_retry(&ctx, "host", "ns", "job", None, Some(root.path()), &names)
                .await
                .unwrap();
        uninstall_fetch_clients();
        assert!(out.error.is_empty(), "{}", out.error);
        assert_eq!(
            out.downloaded,
            ["profile_export_aiperf.json", "sweep-e2e.json"]
        );
        assert_eq!(client.download_calls.get(), 1);
        assert_eq!(clients.sidecar_calls.get(), 1);
    }

    #[tokio::test]
    async fn fetch_uses_an_explicit_dest_dir_as_is() {
        let (ctx, root) = test_ctx();
        let explicit = root.path().join("explicit-target");
        std::fs::create_dir_all(&explicit).expect("mkdir");
        let client = Rc::new(FakeClient::new());
        let clients = Rc::new(FakeClients::new(vec![client.clone()]));
        install_fetch_clients(clients.clone() as Rc<dyn ResultsFetchClients>);
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            None,
            Some(&explicit),
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("fetched");
        uninstall_fetch_clients();
        assert_eq!(out.error, "");
        assert_eq!(client.download_calls.get(), 1);
        assert_eq!(clients.releases.borrow().as_slice(), ["ns/job"]);
    }

    #[tokio::test]
    async fn fetch_cancelled_at_the_top_never_touches_the_client() {
        let (ctx, root) = test_ctx();
        let client = Rc::new(FakeClient::new());
        let clients = Rc::new(FakeClients::new(vec![client.clone()]));
        install_fetch_clients(clients as Rc<dyn ResultsFetchClients>);
        ctx.cancellation().request("ns/job");
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            None,
            Some(root.path()),
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("cancelled result");
        uninstall_fetch_clients();
        assert_eq!(out.error, "Cancelled by CR deletion");
        assert_eq!(client.metrics_calls.get(), 0);
        assert_eq!(client.download_calls.get(), 0);
    }

    #[tokio::test]
    async fn an_empty_string_uid_is_absent_from_the_job_key() {
        // `job_key`'s truthiness gate (`f"{base}@{uid}" if uid else base`):
        // an empty-string UID keys the cache `ns/job`, not `ns/job@`.
        let (ctx, root) = test_ctx();
        let body = json!({"metadata": {"uid": "", "creationTimestamp": "2024-04-25T18:22:03Z"}});
        let epoch = epoch_key_from_body(&body).expect("epoch");
        let expected_dir = run_dir(ctx.results_dir(), "ns", "job", &epoch);
        std::fs::create_dir_all(&expected_dir).expect("mkdir");
        let client = Rc::new(FakeClient::new());
        let clients = Rc::new(FakeClients::new(vec![client.clone()]));
        install_fetch_clients(clients.clone() as Rc<dyn ResultsFetchClients>);
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            Some(&body),
            None,
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("fetched");
        uninstall_fetch_clients();
        assert_eq!(out.error, "");
        assert_eq!(clients.releases.borrow().as_slice(), ["ns/job"]);
        let _ = root;
    }

    #[tokio::test]
    async fn a_panicking_attempt_still_releases_the_client_lease() {
        // The Python closure's try/finally: without it a panic would leak the
        // lease and the bounded cache could never evict the entry.
        let (ctx, root) = test_ctx();
        let client = Rc::new(FakeClient {
            panic_on_metrics: true,
            ..FakeClient::new()
        });
        let clients = Rc::new(FakeClients::new(vec![client]));
        install_fetch_clients(clients.clone() as Rc<dyn ResultsFetchClients>);
        let result = std::panic::AssertUnwindSafe(fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            None,
            Some(root.path()),
            &DEFAULT_KEY_EXPORT_NAMES,
        ))
        .catch_unwind()
        .await;
        uninstall_fetch_clients();
        assert!(result.is_err(), "the panic propagates");
        assert_eq!(
            clients.releases.borrow().as_slice(),
            ["ns/job"],
            "the lease is released even on a panic"
        );
    }

    #[tokio::test]
    async fn an_evicted_client_reresolves_and_completes() {
        // The cache is bounded: a long fetch loop can have its client evicted
        // by another job's tick, and an evicted client raises on every call.
        // The loop must re-resolve per attempt rather than holding the dead
        // client until the stagnation limit fails a run whose results are
        // ready.
        let (ctx, _root) = test_ctx();
        let evicted = Rc::new(FakeClient::new());
        evicted.metrics.borrow_mut().push_back(Err(FetchError::other(
            "ProgressClient.get_metrics() called outside async context; wrap in 'async with ProgressClient(...) as pc:'",
        )));
        // The evicted client's download must not write key files; its metrics
        // error already makes the attempt a no-progress one.
        let live = Rc::new(FakeClient::new());
        let clients = Rc::new(FakeClients::new(vec![live.clone(), evicted.clone()]));
        install_fetch_clients(clients.clone() as Rc<dyn ResultsFetchClients>);
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "bench",
            None,
            Some(ctx.results_dir()),
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("fetched");
        uninstall_fetch_clients();
        assert_eq!(out.error, "");
        assert_eq!(out.downloaded, ["profile_export_aiperf.json"]);
        assert_eq!(evicted.metrics_calls.get(), 1);
        assert_eq!(live.metrics_calls.get(), 1);
        assert_eq!(
            clients.acquires.get(),
            2,
            "the client is re-resolved per attempt"
        );
        assert_eq!(
            clients.releases.borrow().as_slice(),
            ["ns/bench", "ns/bench"],
            "every attempt releases its lease"
        );
    }

    #[tokio::test]
    async fn live_metrics_are_not_cached_as_final_profiling_metrics() {
        let (ctx, _root) = test_ctx();
        let client = Rc::new(FakeClient::new());
        let final_metrics = json!({"metrics": {"request_error_rate": {"avg": 0.0}}});
        client.metrics.borrow_mut().extend([
            Ok(Some(
                json!({"snapshot_kind": "live", "metrics": {"request_latency": {"avg": 10.0}}}),
            )),
            Ok(Some(final_metrics.clone())),
        ]);
        client
            .downloads
            .borrow_mut()
            .push_back(Err(FetchError::other("not ready")));
        install_fetch_clients(Rc::new(FakeClients::new(vec![client.clone()])));
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "bench",
            None,
            Some(ctx.results_dir()),
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("fetched");
        uninstall_fetch_clients();
        assert_eq!(out.error, "");
        assert_eq!(out.metrics, Some(final_metrics));
        assert_eq!(client.metrics_calls.get(), 2);
    }

    #[tokio::test]
    async fn any_qualified_metrics_envelope_is_not_cached_as_final() {
        let (ctx, _root) = test_ctx();
        let client = Rc::new(FakeClient::new());
        let final_metrics = json!({"metrics": {"request_error_rate": {"avg": 0.0}}});
        client.metrics.borrow_mut().extend([
            Ok(Some(
                json!({"snapshot_kind": "partial", "metrics": {"request_error_rate": {"avg": 0.0}}}),
            )),
            Ok(Some(final_metrics.clone())),
        ]);
        client
            .downloads
            .borrow_mut()
            .push_back(Err(FetchError::other("not ready")));
        install_fetch_clients(Rc::new(FakeClients::new(vec![client.clone()])));
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "bench",
            None,
            Some(ctx.results_dir()),
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("fetched");
        uninstall_fetch_clients();
        assert_eq!(out.error, "");
        assert_eq!(out.metrics, Some(final_metrics));
        assert_eq!(client.metrics_calls.get(), 2);
    }

    // -- the sidecar fallback gates ---------------------------------------------

    #[tokio::test]
    async fn the_missing_results_volume_names_itself() {
        let (ctx, _root) =
            test_ctx_with(ManifestEnvironment::default(), Some("definitely-missing"));
        let client = Rc::new(FakeClient::new());
        let clients = Rc::new(FakeClients::new(vec![client.clone()]));
        install_fetch_clients(clients as Rc<dyn ResultsFetchClients>);
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            None,
            Some(ctx.results_dir()),
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("fetch failure surfaces in the result");
        uninstall_fetch_clients();
        assert!(
            out.error
                .contains("does not exist (results volume not mounted)"),
            "{}",
            out.error
        );
        assert!(
            out.error.starts_with("Failed to fetch results: "),
            "{}",
            out.error
        );
        assert_eq!(
            client.download_calls.get(),
            0,
            "no download runs without the volume"
        );
    }

    #[tokio::test]
    async fn the_sidecar_fallback_fills_a_missing_key_file() {
        // Distinct default ports (9090 API / 9091 sidecar): the primary has
        // no key file, the sidecar provides it.
        let (ctx, _root) = test_ctx();
        let primary = Rc::new(FakeClient::new());
        primary
            .downloads
            .borrow_mut()
            .push_back(Ok(vec!["misc.txt".to_owned()]));
        let clients = Rc::new(FakeClients::new(vec![primary]));
        clients
            .sidecar
            .downloads
            .borrow_mut()
            .push_back(Ok(vec!["profile_export_aiperf.json".to_owned()]));
        install_fetch_clients(clients.clone() as Rc<dyn ResultsFetchClients>);
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            None,
            Some(ctx.results_dir()),
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("fetched");
        uninstall_fetch_clients();
        assert_eq!(out.error, "");
        assert_eq!(out.downloaded, ["misc.txt", "profile_export_aiperf.json"]);
        assert_eq!(clients.sidecar_calls.get(), 1);
    }

    #[tokio::test]
    async fn the_sidecar_supplements_a_key_file_unless_ports_collide() {
        let (ctx, _root) = test_ctx();
        let clients = Rc::new(FakeClients::new(vec![Rc::new(FakeClient::new())]));
        install_fetch_clients(clients.clone() as Rc<dyn ResultsFetchClients>);
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            None,
            Some(ctx.results_dir()),
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("fetched");
        uninstall_fetch_clients();
        assert_eq!(out.error, "");
        assert_eq!(
            clients.sidecar_calls.get(),
            1,
            "a primary key file does not suppress the recursive sidecar harvest"
        );

        // Equal ports: no second download even with no key file.
        let manifest = ManifestEnvironment {
            ports: crate::operator::objects::environment::PortSettings {
                api_service: 1234,
                results_sidecar: 1234,
            },
            ..ManifestEnvironment::default()
        };
        let (ctx, _root) = test_ctx_with(manifest, None);
        let primary = Rc::new(FakeClient {
            download_default: Some(vec!["nope.csv".to_owned()]),
            ..FakeClient::new()
        });
        let clients = Rc::new(FakeClients::new(vec![primary]));
        install_fetch_clients(clients.clone() as Rc<dyn ResultsFetchClients>);
        let out = fetch_results_with_retry(
            &ctx,
            "host",
            "ns",
            "job",
            None,
            Some(ctx.results_dir()),
            &DEFAULT_KEY_EXPORT_NAMES,
        )
        .await
        .expect("fetched");
        uninstall_fetch_clients();
        assert_eq!(
            clients.sidecar_calls.get(),
            0,
            "the port collision short-circuits"
        );
        // The download never produced a key file, so the run stays
        // incomplete — but with metrics AND files present the error reads
        // empty (the Python to_fetch_result only phrases the missing halves).
        assert_eq!(out.downloaded, ["nope.csv"]);
    }
}
