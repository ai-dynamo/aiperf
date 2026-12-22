// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error vocabulary for the reconcile engine.
//!
//! [`HandlerError`] carries kopf's `TemporaryError` / `PermanentError`
//! semantics: a temporary failure requeues the handler after an exact delay
//! (kopf's own default is 60 s), a permanent failure ends the handler for
//! the current cause, and any other failure retries with the handler's (or
//! the engine's default) backoff. [`EngineError`] covers the framework's own
//! failures (API rejections, transport), which are throttled per object
//! rather than attributed to a handler. Terminal credential-provider failures
//! from watches instead stop observation and informer supervision.

use std::time::Duration;

use thiserror::Error;

/// Default delay of a `kopf.TemporaryError` raised without an explicit
/// `delay` (`kopf._core.actions.execution.TemporaryError`, `delay=60`).
pub const TEMPORARY_ERROR_DEFAULT_DELAY: Duration = Duration::from_secs(60);

/// The engine default backoff for an arbitrary (non-kopf) handler failure
/// (`kopf.OperatorSettings.execution.default_backoff`, 60 s).
pub const DEFAULT_HANDLER_BACKOFF: Duration = Duration::from_secs(60);

/// The per-object throttle delays for the framework's own errors
/// (`kopf.OperatorSettings.queueing.error_delays`). The last delay repeats
/// while failures continue.
pub const ERROR_THROTTLE_DELAYS: [Duration; 15] = [
    Duration::from_secs(1),
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(3),
    Duration::from_secs(5),
    Duration::from_secs(8),
    Duration::from_secs(13),
    Duration::from_secs(21),
    Duration::from_secs(34),
    Duration::from_secs(55),
    Duration::from_secs(89),
    Duration::from_secs(144),
    Duration::from_secs(233),
    Duration::from_secs(377),
    Duration::from_secs(610),
];

/// A handler's failure classification, mirroring kopf's exception contract.
///
/// Handlers never fail the reconcile cycle itself: every variant is caught
/// by the engine and converted into retry state, exactly as kopf converts
/// handler exceptions into outcomes.
#[derive(Debug, Error)]
pub enum HandlerError {
    /// `kopf.TemporaryError`: retry the handler after `delay`.
    ///
    /// A `None` delay is kopf's explicit `delay=None`: the handler is
    /// retried at the next opportunity without sleeping.
    #[error("{message}")]
    Temporary {
        /// Human-readable reason, persisted as the handler's retry message.
        message: String,
        /// Exact requeue delay; kopf's own default is
        /// [`TEMPORARY_ERROR_DEFAULT_DELAY`].
        delay: Option<Duration>,
    },
    /// `kopf.PermanentError`: the handler is finished (failed) for this
    /// cause; it does not retry until the next cause.
    #[error("{message}")]
    Permanent {
        /// Human-readable reason, persisted as the handler's failure message.
        message: String,
    },
    /// Any other failure: retried with the handler's configured backoff, or
    /// [`DEFAULT_HANDLER_BACKOFF`] when unset, like a non-kopf exception.
    #[error("{message}")]
    Unexpected {
        /// The failure description.
        message: String,
    },
}

impl HandlerError {
    /// A temporary failure with kopf's explicit-delay semantics.
    pub fn temporary(message: impl Into<String>, delay: Duration) -> Self {
        Self::Temporary {
            message: message.into(),
            delay: Some(delay),
        }
    }

    /// A temporary failure retried at the next opportunity (`delay=None` in
    /// kopf).
    pub fn temporary_now(message: impl Into<String>) -> Self {
        Self::Temporary {
            message: message.into(),
            delay: None,
        }
    }

    /// A permanent failure: no retry for the current cause.
    pub fn permanent(message: impl Into<String>) -> Self {
        Self::Permanent {
            message: message.into(),
        }
    }

    /// An arbitrary failure, retried with the handler/default backoff.
    pub fn unexpected(error: impl std::fmt::Display) -> Self {
        Self::Unexpected {
            message: error.to_string(),
        }
    }
}

/// A Kubernetes API rejection with its HTTP status code.
///
/// The engine's claim, patch, and event paths classify solely on `code`
/// (404/409/422/403 drive distinct recovery branches); the reason/message
/// are diagnostics only.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[error("apiserver rejected the request (HTTP {code} {reason})")]
pub struct ApiRejection {
    /// The HTTP status code.
    pub code: u16,
    /// The apiserver's status reason (e.g. `NotFound`, `Conflict`).
    pub reason: String,
}

impl ApiRejection {
    /// Whether the rejection is `404 Not Found`.
    #[must_use]
    pub fn is_not_found(&self) -> bool {
        self.code == 404
    }

    /// Whether the rejection is `403 Forbidden`.
    #[must_use]
    pub fn is_forbidden(&self) -> bool {
        self.code == 403
    }

    /// Whether the rejection is `409 Conflict`.
    #[must_use]
    pub fn is_conflict(&self) -> bool {
        self.code == 409
    }

    /// Whether the rejection is `422 Unprocessable Entity` — the resourceVersion
    /// precondition failure on a guarded JSON patch.
    #[must_use]
    pub fn is_unprocessable(&self) -> bool {
        self.code == 422
    }
}

/// A framework-level failure while reconciling (never a handler failure).
#[derive(Debug, Error)]
pub enum EngineError {
    /// The apiserver rejected a request with a status code.
    #[error(transparent)]
    Api(#[from] ApiRejection),
    /// A transport, decode, or client-construction failure. The message is
    /// closed: it must not echo credentials or request bodies.
    #[error("kubernetes transport: {0}")]
    Transport(String),
    /// Persisted reconcile state is corrupt; never retry it as a network request.
    #[error("invalid persisted operator state: {0}")]
    StateDecode(String),
    /// A concrete local credential-provider timeout or configuration refusal.
    /// It must survive watcher conversion without entering transport retries.
    #[error("kubernetes credential provider: {0}")]
    CredentialProvider(String),
    /// The engine is shutting down; the in-flight cycle stopped early.
    #[error("operator engine is shutting down")]
    Shutdown,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kopf_default_delays_match_the_framework() {
        assert_eq!(TEMPORARY_ERROR_DEFAULT_DELAY, Duration::from_secs(60));
        assert_eq!(DEFAULT_HANDLER_BACKOFF, Duration::from_secs(60));
        let expected = [1_u64, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610];
        assert_eq!(ERROR_THROTTLE_DELAYS.map(|d| d.as_secs()), expected);
    }
}
