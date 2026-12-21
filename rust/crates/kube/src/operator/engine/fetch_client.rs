// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The operator→controller results/progress client port.
//!
//! This module defines the exact call shapes the completion pipeline needs
//! from the HTTP surface, as [`ResultsFetchClient`] (one client) and
//! [`ResultsFetchClients`] (the bounded, lease-counted cache), plus the
//! process-wide installation slot. The implementation lives in
//! `operator::http` (the port of the Python progress client and its
//! bounded client cache); the operator's startup installs it via
//! [`install_fetch_clients`]. This mirrors the Python architecture, where
//! the client cache is a module-level singleton every handler reaches
//! through; here the registry is explicit and lives on the engine's single
//! `LocalSet` thread.
//!
//! The traits are deliberately free of handler types: a port surface
//! describes what a fetch client IS, not what a handler decides, so it lives
//! in the engine beside the clock, the resource APIs, and the cancellation
//! registry rather than in the application-layer handlers crate.

use std::cell::RefCell;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::rc::Rc;

use serde_json::Value;

/// A borrow-scoped future returning `T`, boxed so the trait stays
/// object-safe without requiring `Send`.
///
/// The engine runs handlers on a single-threaded `LocalSet`, matching kopf's
/// one asyncio loop, so these futures never cross a thread.
pub type FetchFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// The Python exception class a fetch failure belongs to, for the
/// handler-level `except` tuples that treat payload-decode failures
/// differently from transport ones.
///
/// The aggregate-fetch helper catches `(aiohttp.ClientError, ConnectionError,
/// TimeoutError, OSError)` and degrades them to a zero-file harvest, but a
/// `json.JSONDecodeError` or an `AttributeError` from a truthy non-object
/// payload escapes the handler so kopf retries it. The harvest handlers must
/// not flatten the second class into the first: a malformed listing treated
/// as "zero files" lets the pre-sentinel recovery commit a partial harvest
/// as complete.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FetchErrorKind {
    /// A payload decode or contract failure (`json.JSONDecodeError`,
    /// `pydantic.ValidationError`, `AttributeError`): outside every Python
    /// caller's `except` tuple, so the handler must let it propagate.
    Decode,
    /// The results listing could not be obtained (a transient status survived
    /// every retry, or the transport failed), so the file set is UNKNOWN.
    ///
    /// This is a deliberate fail-closed extension over the Python oracle,
    /// which degraded the same condition to an empty listing: a harvest that
    /// treated "cannot list" as "nothing to download" committed a zero-file
    /// success. Handlers must retry or fail, never report an empty success.
    Unavailable,
    /// Everything the Python `except` tuples catch (transport, timeout,
    /// refused status, I/O), plus handler-local failures.
    #[default]
    Other,
}

/// A failure of the operator→controller HTTP surface.
///
/// The message is the display text the Python loop interpolates into
/// `f"Failed to fetch results: {e}"`; it must be redacted by the producer and
/// carry no credentials.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[error("{message}")]
pub struct FetchError {
    /// The redacted failure description.
    pub message: String,
    /// The Python exception class, for `except`-tuple parity.
    pub kind: FetchErrorKind,
}

impl FetchError {
    /// An [`FetchErrorKind::Other`] failure from redacted or derived text.
    pub fn other(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: FetchErrorKind::Other,
        }
    }

    /// A [`FetchErrorKind::Decode`] failure: the channel the harvest handlers
    /// propagate for a retry instead of degrading to a zero-file result.
    pub fn decode(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: FetchErrorKind::Decode,
        }
    }

    /// A [`FetchErrorKind::Unavailable`] failure: the listing was never
    /// obtained, so the harvest must not report an empty success.
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: FetchErrorKind::Unavailable,
        }
    }
}

impl From<String> for FetchError {
    fn from(message: String) -> Self {
        Self::other(message)
    }
}

/// The raw `files` array of `GET /api/results/list`, when the controller
/// answered with a payload.
pub type ResultsList = Option<Vec<Value>>;

/// The operator→controller results/progress client.
///
/// This is the exact surface the completion pipeline needs from
/// `operator::http`'s `ProgressClient`. The borrow-scoped futures keep
/// the trait object-safe without requiring `Send`: the engine runs handlers
/// on a single-threaded `LocalSet`, matching kopf's one asyncio loop.
///
/// Contract notes for the implementer:
///
/// - `get_metrics` mirrors `GET /api/metrics`: `Ok(None)` when the controller
///   has no metrics payload; transport failures are `Err`.
/// - `download_all_results` mirrors `GET /api/results/list` +
///   `GET /api/results/files/<path>`: writes the files under `dest_dir` and
///   returns the relative paths written.
/// - `get_progress` mirrors `GET /api/progress`: returns the decoded
///   `JobProgress` payload. A controller connection failure is reported
///   inside the payload (`connection_error` key), not as `Err`, matching
///   `ProgressClient.get_progress`.
pub trait ResultsFetchClient {
    /// Fetch the controller's filtered metrics envelope.
    fn get_metrics<'a>(
        &'a self,
        host: &'a str,
    ) -> FetchFuture<'a, Result<Option<Value>, FetchError>>;
    /// List the controller's advertised result files (`GET /api/results/list`).
    ///
    /// `Ok(None)` when the controller answers an empty payload; `Ok(Some(files))`
    /// carries the raw `files` array otherwise. A decode/contract failure is
    /// `Err` with [`FetchErrorKind::Decode`] — the Python
    /// `json.JSONDecodeError` channel, which the sweep harvest must not
    /// mistake for a transient sidecar state. A listing that could not be
    /// obtained at all (a transient status survived every retry, or the
    /// transport failed) is `Err` with [`FetchErrorKind::Unavailable`]: the
    /// file set is unknown, not empty. This is the same response projection
    /// [`ResultsFetchClient::download_all_results`] lists internally; the
    /// sweep harvest lists first so it can compare `downloaded < listed` and
    /// keep the source JobSet alive on a partial harvest.
    fn get_results_list<'a>(
        &'a self,
        host: &'a str,
    ) -> FetchFuture<'a, Result<Option<Vec<Value>>, FetchError>>;
    /// Download every result file into `dest_dir`, returning relative paths.
    ///
    /// A failure of the internal re-listing's decode is
    /// [`FetchErrorKind::Decode`] (the Python `json.JSONDecodeError` escaping
    /// `download_all_results`); a listing that could not be obtained is
    /// [`FetchErrorKind::Unavailable`] and must never be reported as a
    /// successful empty download; destination I/O and transport failures are
    /// [`FetchErrorKind::Other`], the classes the Python callers' `except`
    /// tuples catch.
    fn download_all_results<'a>(
        &'a self,
        host: &'a str,
        dest_dir: &'a Path,
    ) -> FetchFuture<'a, Result<Vec<String>, FetchError>>;

    /// Fetch the controller's `/api/progress` payload.
    fn get_progress<'a>(&'a self, host: &'a str) -> FetchFuture<'a, Result<Value, FetchError>>;
    /// Send the controller a shutdown signal (`POST /api/shutdown`).
    ///
    /// `Ok(false)` mirrors `ProgressClient.send_shutdown`: the controller
    /// refused or was unreachable without a transport failure. The orphan
    /// recovery path treats every outcome as best-effort.
    fn send_shutdown<'a>(&'a self, host: &'a str) -> FetchFuture<'a, Result<bool, FetchError>>;
}

/// The bounded progress-client cache, keyed by AIPerfJob identity.
///
/// This is the exact surface the completion pipeline needs from
/// `operator::http`. The per-attempt
/// `acquire`/`release` pair is load-bearing: the cache is bounded, so a long
/// fetch loop can have its client evicted by another job's tick, and
/// re-resolving on every attempt both revives an evicted entry and marks this
/// one most-recently-used (`_fetch_once`'s comment).
pub trait ResultsFetchClients {
    /// Acquire the cached client for `key`, creating or reviving the entry.
    fn acquire<'a>(&'a self, key: &'a str) -> FetchFuture<'a, Rc<dyn ResultsFetchClient>>;
    /// Release this handler's lease on the client for `key`.
    fn release<'a>(&'a self, key: &'a str) -> FetchFuture<'a, ()>;
    /// A short-lived client bound to the results-sidecar port
    /// (`ProgressClient(port=RESULTS_SIDECAR)` in the Python; the `async with`
    /// scope's close is the returned handle's drop).
    fn sidecar_client(&self) -> Rc<dyn ResultsFetchClient>;
    /// Close and drop the cached client and dedup state for `key`
    /// (`client_cache.close_progress_client`): the client and its lease, the
    /// warned-pod-restart dedup entry, and the cancellation flag ONLY when it
    /// is unarmed — an armed flag is a live correctness signal that must
    /// survive the close. The completion-claim latch is cleared separately by
    /// the handler-side close helper, not through this seam.
    fn close<'a>(&'a self, key: &'a str) -> FetchFuture<'a, ()>;
}

thread_local! {
    /// The installed client-cache implementation. Installed once at operator
    /// startup by the engine wiring; the completion path cannot run without
    /// it. `RefCell<Option<Rc<_>>>` on the engine's single thread — the same
    /// shape as the Python module-level `client_cache` singleton.
    static FETCH_CLIENTS: RefCell<Option<Rc<dyn ResultsFetchClients>>> =
        const { RefCell::new(None) };
}

/// Install the operator's progress-client cache (called once, at startup).
///
/// This is the seam where the engine binds `operator::http` into the
/// handlers crate without a dependency edge: the handlers crate compiles and
/// tests against fakes, and the operator's startup installs the real cache.
pub fn install_fetch_clients(clients: Rc<dyn ResultsFetchClients>) {
    FETCH_CLIENTS.with(|slot| *slot.borrow_mut() = Some(clients));
}

/// Remove the installed client cache. Test-only teardown: tests share the
/// engine thread's slot, and a leaked fake would poison a later test.
pub fn uninstall_fetch_clients() {
    FETCH_CLIENTS.with(|slot| *slot.borrow_mut() = None);
}

/// The installed client cache, when the engine wiring has provided one.
#[must_use]
pub fn fetch_clients() -> Option<Rc<dyn ResultsFetchClients>> {
    FETCH_CLIENTS.with(|slot| slot.borrow().clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoopClients;

    impl ResultsFetchClients for NoopClients {
        fn acquire<'a>(&'a self, _key: &'a str) -> FetchFuture<'a, Rc<dyn ResultsFetchClient>> {
            panic!("never called")
        }

        fn release<'a>(&'a self, _key: &'a str) -> FetchFuture<'a, ()> {
            panic!("never called")
        }

        fn sidecar_client(&self) -> Rc<dyn ResultsFetchClient> {
            panic!("never called")
        }

        fn close<'a>(&'a self, _key: &'a str) -> FetchFuture<'a, ()> {
            panic!("never called")
        }
    }

    #[test]
    fn the_install_slot_round_trips() {
        assert!(fetch_clients().is_none());
        install_fetch_clients(Rc::new(NoopClients));
        assert!(fetch_clients().is_some());
        uninstall_fetch_clients();
        assert!(fetch_clients().is_none());
    }
}
