// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The preflight error type and the transient/permanent classification.
//!
//! Ports `_is_transient_error`: a transient cluster-API
//! error degrades its check to WARN (the operator retries on the next
//! reconcile); everything else is a permanent FAIL. Classification gates on
//! the error *type*, never on message text — a permanent admission-webhook
//! rejection that happens to mention "connect" must not be downgraded to a
//! warning.

use std::io;

/// A preflight check failure that could not produce a [`CheckResult`](crate::operator::handlers::preflight::models::CheckResult).
///
/// The dispatcher (`OperatorPreflightChecker::run_check`) turns every error a
/// check raises into a result — WARN when [`is_transient`], FAIL otherwise —
/// so this type never escapes `run_all`. The top-level `run_preflight`
/// returns it for contract completeness; today every failure is reported
/// in-band and the `Err` path is never constructed.
#[derive(Debug, thiserror::Error)]
pub enum PreflightError {
    /// A Kubernetes client failure (apiserver `Status`, transport, or
    /// decode).
    #[error(transparent)]
    Client(#[from] kube::Error),
    /// A `SelfSubjectAccessReview` response carried no status block.
    ///
    /// The Python probe raises `ApiException(status=500, reason=...)` so the
    /// caller treats it as a transient apiserver error rather than a
    /// definitive denial. The `Display` reproduces
    /// `kubernetes_asyncio`'s `ApiException.__str__` for that call
    /// (`"(500)\nReason: ...\n"`) because the RBAC check embeds the error
    /// text in its warning message.
    #[error(
        "(500)\nReason: SelfSubjectAccessReview for {verb} {resource} returned no status block; treating as transient apiserver error.\n"
    )]
    AccessReviewWithoutStatus {
        /// The RBAC verb probed.
        verb: String,
        /// The RBAC resource probed.
        resource: String,
    },
    /// A resource quantity from the operator's environment did not parse.
    ///
    /// Python's `parse_cpu`/`parse_memory_*` raise `ValueError`, which the
    /// dispatcher classifies as a permanent FAIL. The `Display` wording
    /// differs from CPython's ("could not convert string to float: ..." —
    /// CPython-specific text), but the classification and the enclosing
    /// "Check failed with error: ..." wrapper are exact.
    #[error("invalid {kind} quantity {value:?}")]
    InvalidQuantity {
        /// Which quantity failed to parse (`"CPU"` or `"memory"`).
        kind: &'static str,
        /// The unparseable value.
        value: String,
    },
}

/// Whether `error` is a transient cluster-API error worth retrying.
///
/// Ports `_is_transient_error`:
///
/// | Python | Here |
/// | --- | --- |
/// | `TimeoutError` | an `io::ErrorKind::TimedOut` in the source chain |
/// | `aiohttp.ClientConnectionError` | a connect-class `hyper_util` error, a `hyper` connection-lost error, or a connection io error |
/// | `ApiException` with `status >= 500` or `== 429` | `kube::Error::Api` with the same codes |
/// | `OSError` with `ECONNREFUSED`/`ECONNRESET`/`ETIMEDOUT`/`EHOSTUNREACH` | the matching `io::ErrorKind`s |
///
/// Everything else is permanent. A 429 is the apiserver's own back-pressure
/// signal (it ships a `Retry-After` header), so it is retryable for the same
/// reason 5xx is.
#[must_use]
pub fn is_transient(error: &PreflightError) -> bool {
    match error {
        // The synthetic 500 from a status-less SelfSubjectAccessReview.
        PreflightError::AccessReviewWithoutStatus { .. } => true,
        PreflightError::Client(client) => is_transient_client(client),
        PreflightError::InvalidQuantity { .. } => false,
    }
}

/// The `kube::Error` arm of the classification.
fn is_transient_client(error: &kube::Error) -> bool {
    if let kube::Error::Api(status) = error {
        return status.code >= 500 || status.code == 429;
    }
    // Walk the source chain: connect/timeout failures surface as
    // `hyper_util` connect errors, `hyper` timeouts, or raw io errors
    // underneath the tower buffer.
    let mut current: &dyn std::error::Error = error;
    loop {
        if let Some(legacy) = current.downcast_ref::<hyper_util::client::legacy::Error>()
            && legacy.is_connect()
        {
            return true;
        }
        // A mid-response disconnect — or a connection that died with the
        // request in flight — is the `ServerDisconnectedError` arm of
        // aiohttp's `ClientConnectionError`, not one of
        // the four `OSError` errnos: hyper surfaces it as
        // `IncompleteMessage`/`ChannelClosed`, whose io source (often
        // `UnexpectedEof`) must not let the errno arm below rule it
        // permanent.
        if let Some(hyper_error) = current.downcast_ref::<hyper::Error>()
            && (hyper_error.is_timeout()
                || hyper_error.is_incomplete_message()
                || hyper_error.is_closed())
        {
            return true;
        }
        if let Some(io_error) = current.downcast_ref::<io::Error>()
            && is_transient_io(io_error)
        {
            return true;
        }
        match current.source() {
            Some(next) => current = next,
            None => return false,
        }
    }
}

/// The `OSError` errno arm: ECONNREFUSED, ECONNRESET, ETIMEDOUT,
/// EHOSTUNREACH, plus EPIPE and ECONNABORTED. The
/// oracle's raw-`OSError` arm lists only the four, but every io error in a
/// `kube::Error` source chain surfaced *through the HTTP client*, where
/// aiohttp wraps any connector `OSError` — a broken pipe or an aborted
/// connection included — into `ClientOSError`/`ServerDisconnectedError`,
/// which its `ClientConnectionError` arm treats as transient.
fn is_transient_io(error: &io::Error) -> bool {
    use io::ErrorKind;
    matches!(
        error.kind(),
        ErrorKind::ConnectionRefused
            | ErrorKind::ConnectionReset
            | ErrorKind::TimedOut
            | ErrorKind::HostUnreachable
            | ErrorKind::BrokenPipe
            | ErrorKind::ConnectionAborted
    )
}

/// Whether `error` belongs to the client failure classes the Python checks
/// catch inline — `(TimeoutError, ApiException, aiohttp.ClientError,
/// OSError)` — i.e. everything except request-construction and
/// response-decode failures, which Python does not catch and the dispatcher
/// turns into a permanent FAIL.
pub(crate) fn is_cluster_client_error(error: &kube::Error) -> bool {
    !matches!(
        error,
        kube::Error::SerdeError(_)
            | kube::Error::FromUtf8(_)
            | kube::Error::BuildRequest(_)
            | kube::Error::HttpError(_)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn api_error(code: u16, reason: &str) -> PreflightError {
        kube::Error::Api(kube::error::ErrorResponse {
            status: "Failure".to_owned(),
            message: String::new(),
            reason: reason.to_owned(),
            code,
        })
        .into()
    }

    /// 5xx and 429 are retryable; other statuses are not.
    #[test]
    fn api_status_classification() {
        for (code, expected) in [
            (500, true),
            (503, true),
            (429, true),
            (400, false),
            (403, false),
            (404, false),
            (422, false),
            (0, false),
        ] {
            assert_eq!(
                is_transient(&api_error(code, "x")),
                expected,
                "status {code}"
            );
        }
    }

    /// Timeout and connection io errors are
    /// transient, including the broken-pipe/aborted-connection errnos the
    /// oracle classifies through aiohttp's `ClientConnectionError` family;
    /// other io errors are not.
    #[test]
    fn timeout_and_connection_errors_are_transient() {
        for kind in [
            io::ErrorKind::ConnectionRefused,
            io::ErrorKind::ConnectionReset,
            io::ErrorKind::TimedOut,
            io::ErrorKind::HostUnreachable,
            io::ErrorKind::BrokenPipe,
            io::ErrorKind::ConnectionAborted,
        ] {
            let error: PreflightError = kube::Error::ReadEvents(io::Error::new(kind, "x")).into();
            assert!(is_transient(&error), "{kind:?}");
        }
        let other: PreflightError =
            kube::Error::ReadEvents(io::Error::new(io::ErrorKind::PermissionDenied, "x")).into();
        assert!(!is_transient(&other));
    }

    /// The synthetic no-status-block review error is transient (status 500).
    #[test]
    fn access_review_without_status_is_transient() {
        let error = PreflightError::AccessReviewWithoutStatus {
            verb: "get".to_owned(),
            resource: "pods".to_owned(),
        };
        assert!(is_transient(&error));
        // The Display reproduces kubernetes_asyncio's ApiException.__str__:
        // "(500)\nReason: <reason>\n".
        assert_eq!(
            error.to_string(),
            "(500)\nReason: SelfSubjectAccessReview for get pods returned no status block; treating as transient apiserver error.\n"
        );
    }

    /// Malformed quantities are permanent.
    #[test]
    fn invalid_quantity_is_permanent() {
        let error = PreflightError::InvalidQuantity {
            kind: "CPU",
            value: "bogus".to_owned(),
        };
        assert!(!is_transient(&error));
    }
}
