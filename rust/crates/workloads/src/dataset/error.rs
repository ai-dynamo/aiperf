// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error types for dataset parsing, composition, storage, and materialization.

use aiperf_core::model::exchange::endpoint::Handle;

/// Result type used throughout the dataset module.
pub type Result<T> = std::result::Result<T, DatasetError>;

/// Structured transport evidence for a failed dataset download.
#[derive(Debug)]
pub struct DownloadError {
    /// HTTP or pseudo-status code attached by the transport, when present.
    pub code: Option<u16>,
    /// The oracle-compatible transport error type.
    pub error_type: String,
    /// Whether connection establishment failed before an origin response.
    /// This is typed transport evidence, never inferred from diagnostic text.
    pub connection_failed: bool,
    /// Redacted transport message, bounded at the public-dataset boundary.
    pub message: String,
    /// Optional wrapped transport cause retained for non-public diagnostics.
    pub cause: Option<String>,
    /// Optional native policy detail appended to non-public diagnostics.
    /// Non-304 redirect context is also retained at the public boundary.
    pub context: Option<String>,
}

impl std::fmt::Display for DownloadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "invalid dataset: failed to download dataset: {}",
            self.error_type
        )?;
        if let Some(code) = self.code {
            write!(formatter, " (code {code})")?;
        }
        if !self.message.is_empty() {
            write!(formatter, ": {}", self.message)?;
        }
        if let Some(cause) = &self.cause {
            write!(formatter, "; caused by: {cause}")?;
        }
        if let Some(context) = &self.context {
            write!(formatter, "; {context}")?;
        }
        Ok(())
    }
}

/// A load-time or materialization error with enough context to fix the input.
#[derive(Debug, thiserror::Error)]
pub enum DatasetError {
    /// Trace hashes and vocabulary token IDs declare distinct authored prompt
    /// identities. Neither may silently take precedence during materialization.
    #[error(
        "{context} declares both trace-hash and exact-token prompt identities; exactly one is allowed"
    )]
    ConflictingPromptIdentity {
        /// Authored conversation and zero-based turn containing the conflict.
        context: String,
    },
    /// Cooperative interruption, preserved for the run owner's classification.
    #[error("{0}")]
    Cancelled(#[from] aiperf_core::clock::cancellation::RunCancellationError),
    /// A dense segment handle does not exist in the selected store.
    #[error("unknown segment handle {0}")]
    UnknownHandle(Handle),
    /// A `u32` segment-store quantity overflowed: more than `u32::MAX` unique
    /// segments interned, a text segment's token count, or a parent handle
    /// shifted past the arena's capacity while concatenating disjoint pools.
    #[error("segment arena exceeded the u32 handle capacity")]
    SegmentCapacityExceeded,
    /// A payload was used in a materialization position that requires another kind.
    #[error("segment handle {handle} contains {actual}, expected {expected}")]
    PayloadKind {
        /// Dense handle of the incompatible payload.
        handle: Handle,
        /// Human-readable expected payload kind.
        expected: &'static str,
        /// Human-readable actual payload kind.
        actual: &'static str,
    },
    /// A supposedly pre-serialized JSON slice is malformed for the requested operation.
    #[error("invalid pre-serialized wire JSON: {0}")]
    InvalidWire(String),
    /// A dataset contains a duplicate session identifier.
    #[error("duplicate dataset session id {0:?}")]
    DuplicateSession(String),
    /// A lookup referenced a session that is not present.
    #[error("unknown dataset session id {0:?}")]
    UnknownSession(String),
    /// A sampler was constructed from no sampleable conversations.
    #[error("dataset sampler requires at least one conversation")]
    EmptySampler,
    /// A dynamic assembly program referenced an unresolved splice key.
    #[error("unresolved dynamic message splice {0:?}")]
    MissingSplice(String),
    /// A [`BodyPlan`](aiperf_core::segment_store::body_plan::BodyPlan) reserved field slot was left
    /// unfilled at materialization, or a fill named a slot the plan never
    /// reserved.
    #[error("invalid body-plan field reservation: {0}")]
    ReservedField(String),
    /// A tokenizer could not encode, decode, or initialize.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    /// A live Mooncake tool-result batch cannot be bound to captured Chat calls.
    #[error("tool-call divergence at turn {turn}: {reason}")]
    ToolCallDivergence {
        /// Zero-based authored turn containing the divergent batch.
        turn: usize,
        /// Bounded, non-secret explanation of the mismatch.
        reason: &'static str,
    },
    /// An internal dataset acquisition task failed, not a row-contract violation.
    #[error("dataset task failed for {task}: {reason}")]
    TaskFailed {
        /// Dataset coordinate identifying the failed task, without credentials.
        task: String,
        /// Failure kind; task panic payloads are deliberately not published.
        reason: &'static str,
    },
    /// A plugin was asked to window without implementing that loader capability.
    /// This is a loader contract failure, not invalid user dataset content.
    #[error("dataset loader {format:?} does not implement windowed loading (plugin contract)")]
    UnsupportedWindowedLoad {
        /// Stable registered format name.
        format: String,
    },
    /// A parsed or composed dataset row violates its format contract.
    #[error("invalid dataset: {0}")]
    Validation(String),
    /// The origin answered a download with a non-success HTTP status, so
    /// callers can tell a definite answer (for example `404`, or a gated
    /// repository's `403`) from a transport or proxy failure. `message` keeps
    /// the origin's reason (bounded) so gated-repository explanations survive.
    #[error("dataset download returned HTTP {status}{}", if message.is_empty() { String::new() } else { format!(": {message}") })]
    HttpStatus {
        /// Origin response status.
        status: u16,
        /// Origin's response body or reason, truncated to a bounded length.
        message: String,
        /// Hugging Face's structured `x-error-code`, when the origin sent one.
        error_code: Option<String>,
        /// The transport's structured error type, including an endpoint-supplied
        /// HTTP reason phrase when one was recorded.
        error_type: String,
        /// Bounded redacted payload retained for the public-dataset boundary.
        /// Unrelated consumers keep using the bounded `message` above.
        public_message: Option<String>,
    },
    /// The transport refused a response body at its configured byte ceiling.
    /// This is typed at the transport boundary so callers never infer a limit
    /// refusal from human-readable error text.
    #[error("dataset response body exceeded its configured byte limit: {0}")]
    ResponseBodyLimit(String),
    /// A download failed before an origin response could be accepted. Keeping
    /// the transport's structured type lets the public-dataset boundary render
    /// the same diagnostic category as the oracle instead of recovering it from
    /// display text.
    #[error("{0}")]
    Download(DownloadError),
    /// A successful status carried no response body.
    #[error("invalid dataset: dataset download returned no response body")]
    NoResponseBody,
    /// A ShareGPT or Spec-Bench URL load failed. This is rendered only at that
    /// public-dataset boundary; unrelated fetch consumers keep their own error
    /// context.
    #[error("{0}")]
    PublicDownload(String),
    /// A remote dataset source failed in a way a retry may fix: a transport
    /// failure, a `429`, or a `5xx`.
    ///
    /// Kept distinct from [`Self::Validation`] and [`Self::HttpStatus`] so the
    /// remote-reference resolver retries exactly the oracle's
    /// `RemoteErrorKind::TRANSIENT` failures and never retries a definite
    /// answer such as a `404` or a gated `403`.
    #[error("{0}")]
    Transient(String),
    /// No registered loader recognized the source probe.
    #[error("no dataset loader recognizes {0}")]
    LoaderNotFound(String),
    /// More than one registered loader recognized the source probe.
    #[error(
        "multiple dataset loaders recognize the source: {}; specify the dataset format \
         explicitly (--custom-dataset-type or the Config `format:` field)",
        .0.join(", ")
    )]
    AmbiguousLoader(Vec<String>),
    /// A gzip source expands beyond the configured decoded-byte ceiling.
    #[error(
        "decoded gzip dataset {path:?} reached {observed_bytes} bytes, exceeding AIPERF_DATASET_MAX_DECODED_BYTES={limit_bytes}; raise AIPERF_DATASET_MAX_DECODED_BYTES or set it to 0 to disable the ceiling"
    )]
    DecodedGzipLimit {
        /// Source path.
        path: std::path::PathBuf,
        /// Configured decoded-byte ceiling.
        limit_bytes: u64,
        /// Decoded bytes observed before stopping.
        observed_bytes: u64,
    },
    /// A host-local dataset setting is invalid.
    #[error(transparent)]
    Environment(#[from] aiperf_core::env::EnvError),
    /// A filesystem operation failed while loading content.
    ///
    /// `Display` is the class label only, while the `std::io::Error` stays the
    /// error's `source()`. Rendering the I/O text in `Display` as
    /// well as exposing it through `source()` printed one failure twice in
    /// anyhow's `{:#}` chain render ("dataset I/O error: Is a directory
    /// (os error 21): Is a directory (os error 21)"). Keeping `#[from]` and
    /// dropping the text from `Display` fixes the duplication without
    /// discarding the cause: callers walking `Error::source()` or
    /// `anyhow::Error::chain()` still recover the `io::Error`, its `kind()`,
    /// and its OS error code. The chain render
    /// is unchanged — "dataset I/O error: Is a directory (os error 21)".
    #[error("dataset I/O error")]
    Io(#[from] std::io::Error),
    /// JSON decoding or encoding failed.
    #[error("dataset JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Endpoint formatting rejected a reconstructed request.
    ///
    /// Deliberately NOT `#[from]`: a `#[from]` field doubles as the error's
    /// `source()`, so anyhow's `{:#}` chain render printed the embedded
    /// endpoint message twice ("invalid endpoint request: X: invalid
    /// endpoint request: X"). The manual [`From`] below keeps
    /// `?` conversions while leaving `source()` empty — the endpoint
    /// variants are plain message strings, so no chain is lost.
    ///
    /// The Display is a transparent passthrough: prefixing the
    /// endpoint message with "dataset request formatting error:" stacked
    /// two prefixes on one failure ("dataset request formatting error:
    /// invalid endpoint request: X").
    #[error("{0}")]
    Endpoint(aiperf_core::endpoints::models::EndpointError),
}

impl DatasetError {
    /// Add the public dataset's tag and already-redacted URL to a URL-load
    /// failure, preserving the transport's structured status and error type.
    ///
    /// The oracle bounds this final diagnostic to 500 characters of the
    /// redacted, Python-trimmed payload plus ASCII `...`. `HttpStatus` retains
    /// a bounded sanitized `public_message` for this irreversible public bound;
    /// its bounded `message` remains for non-public consumers. `None`
    /// is only a fallback for externally constructed errors, not a claim of
    /// original-prefix recovery.
    pub fn into_public_download(self, tag: &str, redacted_url: &str) -> Self {
        let prefix = format!("Failed to download {tag} dataset from {redacted_url}");
        match self {
            Self::HttpStatus {
                status,
                message,
                error_type,
                public_message,
                ..
            } => {
                let message = public_message.unwrap_or(message);
                let error_type =
                    aiperf_core::model::exchange::redact::redact_diagnostic(error_type);
                Self::PublicDownload(format!(
                    "{prefix}: HTTP {status} {error_type}: {}",
                    bounded_public_message(&message)
                ))
            }
            Self::Download(error) => {
                let status = error
                    .code
                    .map(|code| format!("HTTP {code} "))
                    .unwrap_or_default();
                let remedy = error
                    .code
                    .filter(|code| (300..400).contains(code) && *code != 304)
                    .and(error.context.as_deref())
                    .map(|remedy| format!("; {remedy}"))
                    .unwrap_or_default();
                let error_type =
                    aiperf_core::model::exchange::redact::redact_diagnostic(error.error_type);
                Self::PublicDownload(format!(
                    "{prefix}: {status}{}: {}{}",
                    error_type,
                    bounded_public_message(&error.message),
                    remedy
                ))
            }
            Self::NoResponseBody => {
                Self::PublicDownload(format!("{prefix}: the server returned no response"))
            }
            other => other,
        }
    }
}

/// Longest transport message retained by the public-dataset diagnostic.
const MAX_PUBLIC_ERROR_MESSAGE_CHARS: usize = 500;

/// Trim and bound one public-dataset transport message on a character boundary.
fn bounded_public_message(message: &str) -> String {
    // Redact the complete payload before the irreversible bound so a truncated
    // URL cannot leave a credential prefix without its userinfo delimiter.
    let message = aiperf_core::model::exchange::redact::redact_diagnostic(message);
    let message = trim_python_space(&message);
    match message.char_indices().nth(MAX_PUBLIC_ERROR_MESSAGE_CHARS) {
        Some((end, _)) => format!("{}...", &message[..end]),
        None => message.to_owned(),
    }
}

/// Python `str.strip` also removes the C0 file/record/group/unit separators.
pub(crate) fn trim_python_space(message: &str) -> &str {
    message.trim_matches(|ch: char| ch.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&ch))
}

impl From<aiperf_core::endpoints::models::EndpointError> for DatasetError {
    fn from(error: aiperf_core::endpoints::models::EndpointError) -> Self {
        Self::Endpoint(error)
    }
}

impl From<aiperf_core::model::exchange::TokenizerError> for DatasetError {
    fn from(error: aiperf_core::model::exchange::TokenizerError) -> Self {
        use aiperf_core::model::exchange::TokenizerError;
        match error {
            TokenizerError::Encode(msg)
            | TokenizerError::Decode(msg)
            | TokenizerError::Load(msg) => Self::Tokenizer(msg),
            TokenizerError::Io(e) => Self::Io(e),
            TokenizerError::Json(e) => Self::Json(e),
        }
    }
}

/// Absorbs a synthetic-media publication failure into the dataset taxonomy.
///
/// An I/O failure keeps its kind and its operation-prefixed message; everything
/// else becomes a validation failure carrying the publisher's rendered message.
impl From<crate::dataset::media::MediaPublishError> for DatasetError {
    fn from(value: crate::dataset::media::MediaPublishError) -> Self {
        use crate::dataset::media::MediaPublishError;
        match value {
            MediaPublishError::Io { operation, source } => {
                let kind = source.kind();
                Self::Io(std::io::Error::new(kind, format!("{operation}: {source}")))
            }
            error => Self::Validation(error.to_string()),
        }
    }
}

impl From<aiperf_core::model::graph::segment::SegmentPromptError> for DatasetError {
    fn from(value: aiperf_core::model::graph::segment::SegmentPromptError) -> Self {
        use aiperf_core::model::graph::segment::SegmentPromptError;
        match value {
            SegmentPromptError::PayloadKind {
                handle,
                expected,
                actual,
            } => Self::PayloadKind {
                handle,
                expected,
                actual,
            },
            SegmentPromptError::InvalidWire(message) => Self::InvalidWire(message),
            SegmentPromptError::Json(error) => Self::Json(error),
            SegmentPromptError::Segment(error) => Self::from(error),
            SegmentPromptError::Tokenizer(error) => Self::from(error),
        }
    }
}

impl From<aiperf_core::segment_store::error::SegmentError> for DatasetError {
    fn from(value: aiperf_core::segment_store::error::SegmentError) -> Self {
        use aiperf_core::segment_store::error::SegmentError;
        match value {
            SegmentError::UnknownHandle(handle) => Self::UnknownHandle(handle),
            error @ SegmentError::UnsealedChunk(_) => Self::Validation(error.to_string()),
            SegmentError::SegmentCapacityExceeded => Self::SegmentCapacityExceeded,
            SegmentError::PayloadKind {
                handle,
                expected,
                actual,
            } => Self::PayloadKind {
                handle,
                expected,
                actual,
            },
            SegmentError::InvalidWire(message) => Self::InvalidWire(message),
            SegmentError::MissingSplice(key) => Self::MissingSplice(key),
            SegmentError::ReservedField(message) => Self::ReservedField(message),
            SegmentError::Validation(message) => Self::Validation(message),
            SegmentError::Environment(error) => Self::Environment(error),
            error @ SegmentError::CatalogPoisoned => Self::Validation(error.to_string()),
            SegmentError::Archive(message) => Self::Validation(message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The endpoint-formatting conversion must not duplicate the
    /// endpoint message in anyhow's `{:#}` chain render — a `#[from]` field
    /// doubles as `source()`, which printed "invalid endpoint request: X:
    /// invalid endpoint request: X" for a single failure.
    #[test]
    fn endpoint_conversion_renders_the_message_once() {
        let error = DatasetError::from(
            aiperf_core::endpoints::models::EndpointError::InvalidRequest(
                "audio transcription requires audio content".to_owned(),
            ),
        );
        let rendered = format!("{:#}", anyhow::Error::new(error));
        // One prefix total — the endpoint variant renders as a
        // transparent passthrough, not "dataset request formatting error:
        // invalid endpoint request: ...".
        assert_eq!(
            rendered,
            "invalid endpoint request: audio transcription requires audio content"
        );
        assert_eq!(
            rendered
                .matches("audio transcription requires audio content")
                .count(),
            1,
            "the message must render exactly once: {rendered}"
        );
    }

    /// The same rule for the I/O variant.
    ///
    /// If `Io(#[from] std::io::Error)` rendered the `std::io::Error` as both the
    /// message and the error's `source()`, anyhow's `{:#}` chain render would
    /// print one failure twice:
    /// "dataset I/O error: Is a directory (os error 21): Is a directory
    /// (os error 21)". A directory handed to a file-only dataset format
    /// reaches this variant through `JsonlLines`' read
    /// (`aiperf profile --input-file <dir> --custom-dataset-type single_turn`).
    ///
    /// The variant keeps `#[from]` and renders only the class label, so the
    /// cause renders once and stays recoverable. Dropping `#[from]` would drop
    /// the cause from `source()`; this test pins both halves.
    #[test]
    fn io_conversion_renders_the_message_once() {
        let error = DatasetError::from(std::io::Error::other("Is a directory (os error 21)"));

        // The cause must stay reachable: a caller walking `Error::source()`
        // recovers the `io::Error` itself, not just a rendered string. This is
        // the half the previous fix dropped, so it is asserted first.
        let source = std::error::Error::source(&error)
            .expect("the io::Error must remain the variant's source");
        let io = source
            .downcast_ref::<std::io::Error>()
            .expect("source() must downcast to std::io::Error");
        assert_eq!(io.kind(), std::io::ErrorKind::Other);
        assert_eq!(io.to_string(), "Is a directory (os error 21)");

        // The class label is the whole `Display`; the I/O text belongs to the
        // cause, not to the variant.
        assert_eq!(error.to_string(), "dataset I/O error");

        // `anyhow` renders the I/O message exactly once: `Display` supplies
        // the class label and `Error::source()` supplies the underlying cause.
        let rendered = format!("{:#}", anyhow::Error::new(error));
        assert_eq!(rendered, "dataset I/O error: Is a directory (os error 21)");
        assert_eq!(
            rendered.matches("Is a directory (os error 21)").count(),
            1,
            "the message must render exactly once: {rendered}"
        );

        // `anyhow::Error::chain()` exposes the same cause, so a caller can
        // still read the `kind` and OS code off the chain.
        let chained = anyhow::Error::new(DatasetError::from(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "Permission denied (os error 13)",
        )));
        assert!(
            chained
                .chain()
                .any(|cause| cause.downcast_ref::<std::io::Error>().is_some()),
            "anyhow's chain must expose the io::Error: {chained:#}"
        );
    }

    /// The graph segment helpers return a local `SegmentPromptError`;
    /// the conversion must land on the same `DatasetError` variants and restore
    /// the dataset rendering.
    /// `graph-model` pins the matching `Display`/`source` parity on its side.
    #[test]
    fn segment_prompt_error_conversion_restores_dataset_rendering() {
        use aiperf_core::model::graph::segment::SegmentPromptError;

        let error = DatasetError::from(SegmentPromptError::from(
            aiperf_core::model::exchange::TokenizerError::Encode("boom".to_owned()),
        ));
        assert!(matches!(error, DatasetError::Tokenizer(_)));
        assert_eq!(error.to_string(), "tokenizer error: boom");

        let error = DatasetError::from(SegmentPromptError::from(
            aiperf_core::segment_store::error::SegmentError::Archive("bad header".to_owned()),
        ));
        assert!(matches!(error, DatasetError::Validation(_)));
        assert_eq!(error.to_string(), "invalid dataset: bad header");

        let error = DatasetError::from(SegmentPromptError::InvalidWire("empty".to_owned()));
        assert!(matches!(error, DatasetError::InvalidWire(_)));
        assert_eq!(error.to_string(), "invalid pre-serialized wire JSON: empty");
    }

    #[test]
    fn public_download_preserves_status_type_and_oracle_truncation() {
        let error = DatasetError::HttpStatus {
            status: 503,
            message: format!("  {}  ", "x".repeat(600)),
            error_code: None,
            error_type: "Service Unavailable".to_owned(),
            public_message: None,
        }
        .into_public_download("ShareGPT", "https://example.invalid/sharegpt.json");

        assert_eq!(
            error.to_string(),
            format!(
                "Failed to download ShareGPT dataset from https://example.invalid/sharegpt.json: \
                 HTTP 503 Service Unavailable: {}...",
                "x".repeat(500)
            )
        );
    }

    #[test]
    fn public_download_preserves_transport_type_without_leaking_the_wrapped_cause() {
        let error = DatasetError::Download(DownloadError {
            code: None,
            error_type: "ClientConnectorError".to_owned(),
            message: "connection refused".to_owned(),
            cause: Some("wrapped socket detail".to_owned()),
            connection_failed: false,
            context: None,
        })
        .into_public_download("SpecBench", "http://127.0.0.1:1/question.jsonl");

        assert_eq!(
            error.to_string(),
            "Failed to download SpecBench dataset from http://127.0.0.1:1/question.jsonl: \
             ClientConnectorError: connection refused"
        );
    }

    #[test]
    fn download_display_preserves_structure_without_dangling_separators() {
        let error = DownloadError {
            code: Some(302),
            error_type: "Dataset Redirect".to_owned(),
            connection_failed: false,
            message: String::new(),
            cause: Some("redirect parser detail".to_owned()),
            context: Some("native redirect policy".to_owned()),
        };
        assert_eq!(
            error.to_string(),
            "invalid dataset: failed to download dataset: Dataset Redirect (code 302); caused by: \
             redirect parser detail; native redirect policy"
        );
    }

    #[test]
    fn public_download_preserves_only_the_redirect_remedy() {
        let redirect = DatasetError::Download(DownloadError {
            code: Some(302),
            error_type: "Dataset Redirect".to_owned(),
            connection_failed: false,
            message: "dataset redirect target refused".to_owned(),
            cause: None,
            context: Some("load the local copy with --input-file".to_owned()),
        })
        .into_public_download("SpecBench", "https://example.invalid/question.jsonl");
        assert_eq!(
            redirect.to_string(),
            "Failed to download SpecBench dataset from https://example.invalid/question.jsonl: \
             HTTP 302 Dataset Redirect: dataset redirect target refused; load the local copy with --input-file"
        );

        let not_modified = DatasetError::Download(DownloadError {
            code: Some(304),
            error_type: "Not Modified".to_owned(),
            connection_failed: false,
            message: String::new(),
            cause: None,
            context: Some("unconditional 304 policy".to_owned()),
        })
        .into_public_download("ShareGPT", "https://example.invalid/sharegpt.json");
        assert_eq!(
            not_modified.to_string(),
            "Failed to download ShareGPT dataset from https://example.invalid/sharegpt.json: \
             HTTP 304 Not Modified: "
        );
    }

    #[test]
    fn public_download_trims_python_space_and_leaves_parser_errors_unchanged() {
        assert_eq!(
            bounded_public_message("\u{001c} controlled \u{001f}"),
            "controlled"
        );
        let parser = DatasetError::Validation("inline record 0: invalid JSON".to_owned())
            .into_public_download("ShareGPT", "https://example.invalid/sharegpt.json");
        assert!(matches!(parser, DatasetError::Validation(_)));
        assert_eq!(
            parser.to_string(),
            "invalid dataset: inline record 0: invalid JSON"
        );
    }

    #[test]
    fn public_download_redacts_credentials_in_the_transport_reason() {
        let reason =
            "Backend https://reason-user:reason-password@reason.invalid/ Dataset Backend Refusal"
                .to_owned();
        for error in [
            DatasetError::HttpStatus {
                status: 503,
                message: "controlled failure".to_owned(),
                error_code: None,
                error_type: reason.clone(),
                public_message: None,
            },
            DatasetError::Download(DownloadError {
                code: Some(503),
                error_type: reason,
                message: "controlled failure".to_owned(),
                cause: None,
                connection_failed: false,
                context: None,
            }),
        ] {
            let message = error
                .into_public_download("SpecBench", "https://example.invalid/question.jsonl")
                .to_string();
            assert!(
                message.contains("https://<redacted>@reason.invalid/"),
                "{message}"
            );
            assert!(!message.contains("reason-user"), "{message}");
            assert!(!message.contains("reason-password"), "{message}");
        }

        let benign = DatasetError::HttpStatus {
            status: 503,
            message: "controlled failure".to_owned(),
            error_code: None,
            error_type: "Custom Repository Reason".to_owned(),
            public_message: None,
        }
        .into_public_download("SpecBench", "https://example.invalid/question.jsonl");
        assert!(
            benign
                .to_string()
                .contains("HTTP 503 Custom Repository Reason: controlled failure")
        );
    }

    #[test]
    fn public_download_names_an_absent_response() {
        let error = DatasetError::NoResponseBody
            .into_public_download("ShareGPT", "https://example.invalid/sharegpt.json");
        assert_eq!(
            error.to_string(),
            "Failed to download ShareGPT dataset from https://example.invalid/sharegpt.json: \
             the server returned no response"
        );
    }
}
