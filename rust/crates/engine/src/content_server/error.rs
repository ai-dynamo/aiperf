// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Content-server library errors without an application-layer error dependency.

/// Error returned by content-server validation, preparation, or lifecycle work.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ContentServerError {
    /// Authored or derived configuration violates the server contract.
    #[error("{0}")]
    InvalidConfiguration(String),
    /// A filesystem or socket operation failed.
    #[error("{operation}: {source}")]
    Io {
        /// Human-readable operation being attempted.
        operation: String,
        /// Underlying operating-system error.
        #[source]
        source: std::io::Error,
    },
    /// The supervised serving task could not be joined.
    #[error("content-server task failed: {0}")]
    Task(String),
    /// Graceful connection drain exceeded its bound, so remaining connections
    /// were aborted. The serving task is aborted too if reaping them does not
    /// finish inside its own bounded window.
    #[error(
        "content-server graceful shutdown timed out after {timeout:?}; aborted remaining connections"
    )]
    ShutdownTimeout {
        /// Time allowed for active connections to finish.
        timeout: std::time::Duration,
    },
    /// An advertised base URL could not be parsed.
    #[error("invalid content-server URL {input:?}: {source}")]
    Url {
        /// Authored URL value.
        input: String,
        /// URL parser failure.
        #[source]
        source: url::ParseError,
    },
}

impl ContentServerError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidConfiguration(message.into())
    }

    pub fn io(operation: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            operation: operation.into(),
            source,
        }
    }

    pub fn url(input: impl Into<String>, source: url::ParseError) -> Self {
        let input = input.into();
        Self::Url {
            // Redact before retention, not only at Display: library callers can
            // inspect the error and the publication conversion preserves `input`.
            input: aiperf_core::model::exchange::redact::redact_url(&input),
            source,
        }
    }
}

impl From<ContentServerError> for aiperf_workloads::dataset::media::MediaPublishError {
    fn from(error: ContentServerError) -> Self {
        match error {
            ContentServerError::Io { operation, source } => Self::Io { operation, source },
            ContentServerError::Url { input, source } => Self::Url { input, source },
            error => Self::Rejected(error.to_string()),
        }
    }
}

/// Content-server library result.
pub type Result<T> = std::result::Result<T, ContentServerError>;

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;
    use aiperf_workloads::dataset::error::DatasetError;
    use aiperf_workloads::dataset::media::MediaPublishError;

    #[test]
    fn publication_conversion_preserves_display_and_source_chain() {
        for original in [
            ContentServerError::invalid("invalid media"),
            ContentServerError::io(
                "publishing media",
                std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied"),
            ),
            ContentServerError::Task("join failed".into()),
            ContentServerError::ShutdownTimeout {
                timeout: std::time::Duration::from_secs(5),
            },
            ContentServerError::url("not a URL", url::ParseError::RelativeUrlWithoutBase),
        ] {
            let is_io = matches!(&original, ContentServerError::Io { .. });
            let is_url = matches!(&original, ContentServerError::Url { .. });
            let display = original.to_string();
            let mut chain = Vec::new();
            let mut source = original.source();
            while let Some(error) = source {
                chain.push(error.to_string());
                source = error.source();
            }
            let converted = MediaPublishError::from(original);
            assert_eq!(converted.to_string(), display);
            let mut converted_chain = Vec::new();
            let mut source = converted.source();
            while let Some(error) = source {
                converted_chain.push(error.to_string());
                source = error.source();
            }
            assert_eq!(converted_chain, chain);
            if is_url {
                assert!(converted.source().unwrap().is::<url::ParseError>());
            }
            if let MediaPublishError::Io { source, .. } = &converted {
                assert_eq!(source.kind(), std::io::ErrorKind::PermissionDenied);
            }
            let dataset = DatasetError::from(converted);
            assert_eq!(matches!(&dataset, DatasetError::Io(_)), is_io);
            if let DatasetError::Io(source) = &dataset {
                assert_eq!(dataset.to_string(), "dataset I/O error");
                assert_eq!(source.kind(), std::io::ErrorKind::PermissionDenied);
                assert_eq!(source.to_string(), display);
                assert!(dataset.source().unwrap().is::<std::io::Error>());
            } else {
                assert_eq!(dataset.to_string(), format!("invalid dataset: {display}"));
                assert!(dataset.source().is_none());
            }
        }
    }
}
