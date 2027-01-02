// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! User-facing errors for remote dataset sources.
//!
//! Every message is `Cannot use <redacted ref>: <what>. <hint>` so the remedy
//! travels with the failure. `what` and `hint` routinely embed text from a
//! library exception that quotes the request URL, so both are redacted before
//! they are stored.

use std::fmt;

use aiperf_core::model::exchange::redact::redact_string;
use aiperf_core::model::exchange::redact::redact_url;

/// Why a remote dataset source could not be used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RemoteErrorKind {
    /// The source needs credentials that this run does not have.
    AuthMissing,
    /// The source refused the credentials this run presented.
    AuthDenied,
    /// The publisher has gated the source behind accepted terms.
    Gated,
    /// The source or one of its files does not exist.
    NotFound,
    /// The named revision does not exist.
    RevisionNotFound,
    /// The `aiperf.json` manifest is malformed or contradicts the reference.
    ManifestInvalid,
    /// The manifest requires a capability this AIPerf does not have.
    Incompatible,
    /// The downloaded bytes do not match the digest the manifest declares.
    ChecksumMismatch,
    /// The scheme needs a capability the native build does not carry.
    MissingDependency,
    /// The local remote-dataset cache path is not safe to read or write.
    UnsafePath,
    /// The request failed in transport before any origin response: the
    /// connection could not be established, or (S3) the SDK could not
    /// dispatch the request, which can include a post-connect send failure.
    ConnectionFailed,
    /// Another failure, such as HTTP 429/5xx, is worth retrying.
    Transient,
}

impl RemoteErrorKind {
    /// Stable machine-readable spelling. `connection_failed` is the native
    /// refinement of the oracle's broader transient class.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AuthMissing => "auth_missing",
            Self::AuthDenied => "auth_denied",
            Self::Gated => "gated",
            Self::NotFound => "not_found",
            Self::RevisionNotFound => "revision_not_found",
            Self::ManifestInvalid => "manifest_invalid",
            Self::Incompatible => "incompatible",
            Self::ChecksumMismatch => "checksum_mismatch",
            Self::MissingDependency => "missing_dependency",
            Self::UnsafePath => "unsafe_path",
            Self::ConnectionFailed => "connection_failed",
            Self::Transient => "transient",
        }
    }

    /// Whether the resolver's bounded retry policy covers this failure.
    #[must_use]
    pub fn is_retryable(self) -> bool {
        matches!(self, Self::ConnectionFailed | Self::Transient)
    }
}

/// Where in the resolution flow the failure happened.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RemoteStage {
    /// Parsing the reference itself.
    Parse,
    /// Checking access and pinning the version.
    Access,
    /// Downloading the data into the local cache.
    Materialize,
}

impl RemoteStage {
    /// Stable machine-readable spelling, matching the oracle's enum values.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Parse => "parse",
            Self::Access => "access",
            Self::Materialize => "materialize",
        }
    }
}

/// The subsystem whose failure produced a remote-dataset error.
///
/// Network provenance is positive evidence that the submitting host, rather
/// than the remote source or its local cache, prevented resolution. It is never
/// inferred from operating-system error text: a local NFS read can report the
/// same errno as a socket.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RemoteErrorOrigin {
    /// A socket, DNS, TLS, or HTTP transport operation failed before an HTTP
    /// status response was accepted.
    Network,
    /// Validation, an origin response, or local cache/manifest I/O failed.
    Local,
}

/// A remote dataset reference that cannot be used, with the fix in the message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RemoteError {
    /// The reference with credentials redacted.
    pub ref_display: String,
    /// Why it could not be used.
    pub kind: RemoteErrorKind,
    /// Where the failure happened.
    pub stage: RemoteStage,
    /// Whether the failure came from the network or from local/origin handling.
    pub origin: RemoteErrorOrigin,
    /// What went wrong.
    pub what: String,
    /// The remedy.
    pub hint: String,
}

impl RemoteError {
    /// Build a local or origin-response error, redacting both the reference and
    /// the explanatory text. Transport failures use [`Self::network`] instead.
    #[must_use]
    pub fn new(
        reference: &str,
        kind: RemoteErrorKind,
        stage: RemoteStage,
        what: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self::with_origin(reference, kind, stage, RemoteErrorOrigin::Local, what, hint)
    }

    /// Build an error with positive network-transport provenance.
    #[must_use]
    pub fn network(
        reference: &str,
        kind: RemoteErrorKind,
        stage: RemoteStage,
        what: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self::with_origin(
            reference,
            kind,
            stage,
            RemoteErrorOrigin::Network,
            what,
            hint,
        )
    }

    fn with_origin(
        reference: &str,
        kind: RemoteErrorKind,
        stage: RemoteStage,
        origin: RemoteErrorOrigin,
        what: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            ref_display: redact_url(reference),
            kind,
            stage,
            origin,
            // `redact_string` handles assignment-shaped secrets only; it does
            // no URL userinfo or query-parameter handling, so a library error
            // that quotes the request URL needs `redact_url` on top.
            what: redact_url(&redact_string(&what.into())),
            hint: redact_url(&redact_string(&hint.into())),
        }
    }

    /// Whether this is an eligible host-network deferral failure.
    ///
    /// Connection failures and other retryable transport failures require positive
    /// network provenance. Local cache/manifest I/O, HTTP status responses, TLS,
    /// protocol and validation errors are excluded by the transport adapters.
    #[must_use]
    pub fn is_network_failure(&self) -> bool {
        matches!(
            self.kind,
            RemoteErrorKind::ConnectionFailed | RemoteErrorKind::Transient
        ) && self.origin == RemoteErrorOrigin::Network
    }
}

impl fmt::Display for RemoteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = format!(
            "Cannot use {}: {}. {}",
            self.ref_display, self.what, self.hint
        );
        write!(formatter, "{}", message.trim_end())
    }
}

impl std::error::Error for RemoteError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_carries_the_reference_the_reason_and_the_hint() {
        let error = RemoteError::new(
            "hf://org/repo",
            RemoteErrorKind::NotFound,
            RemoteStage::Access,
            "the repo does not exist",
            "Check the reference",
        );
        assert_eq!(
            error.to_string(),
            "Cannot use hf://org/repo: the repo does not exist. Check the reference"
        );
    }

    #[test]
    fn network_classification_uses_recorded_provenance_not_error_text() {
        let local_error = RemoteError::new(
            "https://bucket.test/data",
            RemoteErrorKind::Transient,
            RemoteStage::Access,
            "reading its manifest failed (Connection reset by peer (os error 104))",
            "Retry",
        );
        assert_eq!(local_error.origin, RemoteErrorOrigin::Local);
        assert!(!local_error.is_network_failure());

        let transport_error = RemoteError::network(
            "https://bucket.test/data",
            RemoteErrorKind::Transient,
            RemoteStage::Access,
            "the download failed (error sending request for url (https://bucket.test/data))",
            "Retry",
        );
        assert_eq!(transport_error.origin, RemoteErrorOrigin::Network);
        assert!(transport_error.is_network_failure());

        let http_status = RemoteError::new(
            "https://bucket.test/data",
            RemoteErrorKind::Transient,
            RemoteStage::Access,
            "the server is unavailable (HTTP 503)",
            "Retry",
        );
        assert!(!http_status.is_network_failure());
    }

    #[test]
    fn network_deferral_requires_both_an_eligible_kind_and_transport_provenance() {
        for kind in [
            RemoteErrorKind::ConnectionFailed,
            RemoteErrorKind::Transient,
        ] {
            let network = RemoteError::network(
                "https://bucket.test/data",
                kind,
                RemoteStage::Access,
                "transport failed",
                "Retry from the acquiring pod",
            );
            assert!(network.is_network_failure(), "{kind:?}");
            let local = RemoteError::new(
                "https://bucket.test/data",
                kind,
                RemoteStage::Access,
                "local operation reported a connection error",
                "Repair local input",
            );
            assert!(!local.is_network_failure(), "{kind:?}");
        }
        for kind in [
            RemoteErrorKind::AuthMissing,
            RemoteErrorKind::AuthDenied,
            RemoteErrorKind::Gated,
            RemoteErrorKind::NotFound,
            RemoteErrorKind::RevisionNotFound,
            RemoteErrorKind::ManifestInvalid,
            RemoteErrorKind::Incompatible,
            RemoteErrorKind::ChecksumMismatch,
            RemoteErrorKind::MissingDependency,
            RemoteErrorKind::UnsafePath,
        ] {
            let error = RemoteError::network(
                "https://bucket.test/data",
                kind,
                RemoteStage::Access,
                "terminal condition",
                "Repair the condition",
            );
            assert!(!error.is_network_failure(), "{kind:?}");
        }
    }

    #[test]
    fn a_presigned_reference_is_redacted_in_every_field() {
        let error = RemoteError::new(
            "https://bucket.s3.amazonaws.com/t.jsonl?X-Amz-Signature=secret",
            RemoteErrorKind::Transient,
            RemoteStage::Access,
            "the connection failed",
            "Retry",
        );
        assert!(!error.to_string().contains("secret"), "{error}");
    }
}
