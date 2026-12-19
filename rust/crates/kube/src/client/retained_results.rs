// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Epoch-pinned retained results over an explicitly configured operator authority.

use super::results_policy::MAX_ARTIFACT_BYTES;
use super::*;

const MAX_METADATA_BYTES: u64 = 16 * 1024 * 1024;

/// First retry delay after a retryable listing or artifact GET failure.
const RETRY_BASE_DELAY: Duration = Duration::from_millis(100);

/// Ceiling on the doubling retry delay.
const RETRY_MAX_DELAY: Duration = Duration::from_secs(2);

/// Interval between listing polls while the pinned epoch is not yet ready.
const READINESS_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Upper bound on the buffer reserved up front from a response length hint.
/// Streaming bounds stay independent of the hint.
const MAX_INITIAL_RESERVATION: u64 = 1024 * 1024;

/// A validated retained path and a size hint only for explicitly uncompressed data.
#[derive(Debug)]
pub struct File {
    /// Display path used by the retained artifact route.
    pub name: String,
    /// Exact identity size when the peer explicitly reports `compressed: false`.
    pub identity_size: Option<u64>,
}

#[derive(Debug, thiserror::Error)]
enum TransferFailure {
    #[error("retained operator results returned HTTP {0}")]
    Status(reqwest::StatusCode),
    #[error("retained operator results {kind} failure")]
    Transport { kind: &'static str, retryable: bool },
}

impl TransferFailure {
    fn from_reqwest(error: reqwest::Error) -> Self {
        let kind = if error.is_timeout() {
            "timeout"
        } else if error.is_connect() {
            "connect"
        } else if error.is_body() {
            "body"
        } else if error.is_decode() {
            "decode"
        } else {
            "request"
        };
        Self::Transport {
            kind,
            retryable: error.is_timeout()
                || error.is_connect()
                || error.is_body()
                || Self::closed_before_response(&error),
        }
    }

    /// The peer closed the connection after the GET was written but before a
    /// complete response head arrived. The connection pool does not replay a
    /// written request, and a GET is safe to repeat.
    fn closed_before_response(error: &reqwest::Error) -> bool {
        let mut cause = std::error::Error::source(error);
        while let Some(source) = cause {
            if source
                .downcast_ref::<hyper::Error>()
                .is_some_and(hyper::Error::is_incomplete_message)
            {
                return true;
            }
            cause = source.source();
        }
        false
    }

    fn from_body_reqwest(error: reqwest::Error) -> Self {
        // Reqwest classifies failed chunk frames as Decode. Only the typed
        // underlying HTTP transport I/O chain makes those failures retryable;
        // a completed but invalid payload is not a transfer retry.
        let mut cause = std::error::Error::source(&error);
        let mut http_transport = false;
        while let Some(source) = cause {
            http_transport |= source.downcast_ref::<hyper::Error>().is_some();
            if http_transport
                && source
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| {
                        matches!(
                            error.kind(),
                            std::io::ErrorKind::UnexpectedEof
                                | std::io::ErrorKind::ConnectionReset
                                | std::io::ErrorKind::ConnectionAborted
                                | std::io::ErrorKind::BrokenPipe
                                | std::io::ErrorKind::NotConnected
                                | std::io::ErrorKind::TimedOut
                                | std::io::ErrorKind::Interrupted
                        )
                    })
            {
                return Self::Transport {
                    kind: "body",
                    retryable: true,
                };
            }
            cause = source.source();
        }
        Self::from_reqwest(error)
    }

    fn retryable(&self) -> bool {
        match self {
            Self::Status(status) => status.is_server_error(),
            Self::Transport { retryable, .. } => *retryable,
        }
    }
}

/// Why a retained-results operation returned no evidence.
///
/// Callers decide on the variant: unavailable evidence can be waited out or
/// abstained from, while a refusal must not be treated as missing data.
/// Messages carry the redacted cause chain and never the request URL or the
/// peer's error body.
#[derive(Debug, thiserror::Error)]
pub enum RetainedResultsError {
    /// The pinned epoch's evidence cannot be obtained now: a not-found listing
    /// or artifact, a listing that never became ready, an exhausted deadline,
    /// or a transient transport or server failure that outlasted the retries.
    #[error("{0:#}")]
    Unavailable(anyhow::Error),
    /// The actual response body exceeded the caller's artifact or metadata budget.
    #[error("retained result response exceeded its byte bound")]
    BodyLimitExceeded,
    /// The read was refused: invalid configuration, an identity mismatch, an
    /// unsafe path, a redirect, or an undecodable payload.
    #[error("{0:#}")]
    Refused(anyhow::Error),
}

impl RetainedResultsError {
    fn classify(error: anyhow::Error) -> Self {
        if error.chain().any(|cause| cause.is::<BodyLimitExceeded>()) {
            return Self::BodyLimitExceeded;
        }
        let unavailable = error.chain().any(|cause| {
            cause.is::<tokio::time::error::Elapsed>()
                || cause
                    .downcast_ref::<TransferFailure>()
                    .is_some_and(|failure| match failure {
                        TransferFailure::Status(status) => {
                            *status == reqwest::StatusCode::NOT_FOUND || failure.retryable()
                        }
                        TransferFailure::Transport { retryable, .. } => *retryable,
                    })
        });
        if unavailable {
            Self::Unavailable(error)
        } else {
            Self::Refused(error)
        }
    }
}

/// The actual response body exceeded the caller's artifact or metadata budget.
#[derive(Debug, thiserror::Error)]
#[error("retained result response exceeded its byte bound")]
struct BodyLimitExceeded;

/// Refuse a retained artifact name outside the archive's logical-name grammar.
///
/// Spaces and Unicode are valid artifact names; the URL builder encodes each
/// segment. Traversal, markers, controls and private stores stay refused.
fn ensure_addressable(name: &str) -> Result<()> {
    ensure!(
        aiperf_results::results_layout::artifact_path::is_addressable_artifact_path(name),
        "retained artifact name is not an addressable relative path"
    );
    Ok(())
}

/// Retained storage for one child incarnation, independent of surviving Pods.
///
/// The caller supplies the operator's configured authority, never a URL taken
/// from a child CR or result listing. This transport needs no Service-proxy RBAC.
pub struct Session {
    endpoint: url::Url,
    namespace: String,
    job: String,
    epoch: String,
}

impl Session {
    /// Pin an operator-configured authority and an exact decimal run epoch.
    pub fn new(
        base_url: &str,
        namespace: &str,
        job: &str,
        epoch: &str,
    ) -> std::result::Result<Self, RetainedResultsError> {
        Self::pin(base_url, namespace, job, epoch).map_err(RetainedResultsError::Refused)
    }

    fn pin(base_url: &str, namespace: &str, job: &str, epoch: &str) -> Result<Self> {
        ensure_dns_label(namespace, "result namespace")?;
        ensure_dns_subdomain(job, "result job ID")?;
        ensure_decimal_epoch(epoch)?;
        let mut endpoint = url::Url::parse(base_url)
            .map_err(|_| anyhow::anyhow!("invalid configured operator results URL"))?;
        ensure!(
            matches!(endpoint.scheme(), "http" | "https")
                && endpoint.host_str().is_some()
                && endpoint.username().is_empty()
                && endpoint.password().is_none()
                && endpoint.query().is_none()
                && endpoint.fragment().is_none(),
            "configured operator results URL must be HTTP(S) without credentials, query or fragment"
        );
        {
            let mut path = endpoint.path_segments_mut().map_err(|_| {
                anyhow::anyhow!("operator results URL cannot contain path segments")
            })?;
            path.pop_if_empty()
                .extend(["api", "v1", "results", namespace, job, "runs", epoch]);
        }
        Ok(Self {
            endpoint,
            namespace: namespace.to_owned(),
            job: job.to_owned(),
            epoch: epoch.to_owned(),
        })
    }

    /// Wait for the pinned epoch's ready marker and return validated entries.
    /// Compressed storage sizes never become decompressed identity lengths.
    pub fn files(&self) -> std::result::Result<Vec<File>, RetainedResultsError> {
        self.list().map_err(RetainedResultsError::classify)
    }

    fn list(&self) -> Result<Vec<File>> {
        let policy = results_policy::Policy::load()?;
        Self::run(async {
            tokio::time::timeout(policy.request, async {
                let client = Self::client()?;
                loop {
                    let bytes = Self::read_with_retries(
                        &client,
                        self.endpoint.clone(),
                        MAX_METADATA_BYTES,
                        policy.retries,
                    )
                    .await?;
                    let value: Value =
                        serde_json::from_slice(&bytes).context("decode retained result listing")?;
                    ensure!(
                        value["namespace"].as_str() == Some(self.namespace.as_str())
                            && value["job_id"].as_str() == Some(self.job.as_str())
                            && value["epoch"].as_str() == Some(self.epoch.as_str()),
                        "retained result listing does not match the pinned child epoch"
                    );
                    match value["ready"].as_bool() {
                        Some(true) => {
                            return value["files"]
                                .as_array()
                                .context("retained result listing has no files array")?
                                .iter()
                                .map(|entry| {
                                    let name = entry["name"]
                                        .as_str()
                                        .context("retained result file has no name")?;
                                    ensure_addressable(name)?;
                                    let identity_size =
                                        if entry["compressed"].as_bool() == Some(false) {
                                            entry["size_bytes"].as_u64()
                                        } else {
                                            None
                                        };
                                    Ok(File {
                                        name: name.to_owned(),
                                        identity_size,
                                    })
                                })
                                .collect();
                        }
                        Some(false) => tokio::time::sleep(READINESS_POLL_INTERVAL).await,
                        None => anyhow::bail!("retained result listing has no readiness verdict"),
                    }
                }
            })
            .await
            .context("retained result readiness deadline exceeded")?
        })
    }

    /// Download a validated artifact, bounding actual decompressed response bytes.
    pub fn download(
        &self,
        filename: &str,
        maximum_bytes: u64,
    ) -> std::result::Result<Vec<u8>, RetainedResultsError> {
        self.fetch(filename, maximum_bytes)
            .map_err(RetainedResultsError::classify)
    }

    fn fetch(&self, filename: &str, maximum_bytes: u64) -> Result<Vec<u8>> {
        ensure_addressable(filename)?;
        ensure!(
            maximum_bytes <= MAX_ARTIFACT_BYTES,
            "retained result artifact exceeds byte bound"
        );
        let mut endpoint = self.endpoint.clone();
        endpoint
            .path_segments_mut()
            .map_err(|_| anyhow::anyhow!("operator results URL cannot contain path segments"))?
            .extend(filename.split('/'));
        let policy = results_policy::Policy::load()?;
        Self::run(async {
            tokio::time::timeout(policy.download, async {
                Self::read_with_retries(&Self::client()?, endpoint, maximum_bytes, policy.retries)
                    .await
            })
            .await
            .context("retained result download deadline exceeded")?
        })
    }

    /// Drive one bounded operation on a private runtime.
    ///
    /// The runtime is shut down in the background so an expired deadline
    /// returns promptly instead of waiting for blocking work it abandoned,
    /// such as a slow DNS lookup on the resolver's blocking pool.
    fn run<T>(operation: impl std::future::Future<Output = Result<T>>) -> Result<T> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let result = runtime.block_on(operation);
        runtime.shutdown_background();
        result
    }

    fn client() -> Result<reqwest::Client> {
        reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .context("create retained operator results client")
    }

    async fn read_with_retries(
        client: &reqwest::Client,
        endpoint: url::Url,
        maximum: u64,
        retries: u32,
    ) -> Result<Vec<u8>> {
        let mut attempt = 0;
        loop {
            let result = Self::read(client, endpoint.clone(), maximum).await;
            let retryable = result
                .as_ref()
                .err()
                .and_then(|error| error.downcast_ref::<TransferFailure>())
                .is_some_and(TransferFailure::retryable);
            if !retryable || attempt >= retries {
                return result;
            }
            let delay = RETRY_BASE_DELAY
                .saturating_mul(1_u32 << attempt.min(5))
                .min(RETRY_MAX_DELAY);
            tokio::time::sleep(delay).await;
            attempt += 1;
        }
    }

    async fn read(client: &reqwest::Client, endpoint: url::Url, maximum: u64) -> Result<Vec<u8>> {
        // Do not print the request URL or peer error body in credential diagnostics.
        let mut response = client
            .get(endpoint)
            .send()
            .await
            .map_err(TransferFailure::from_reqwest)?;
        if !response.status().is_success() {
            return Err(TransferFailure::Status(response.status()).into());
        }
        if response.content_length().is_some_and(|size| size > maximum) {
            return Err(BodyLimitExceeded.into());
        }
        let reservation = response
            .content_length()
            .unwrap_or(0)
            .min(MAX_INITIAL_RESERVATION);
        let mut bytes = Vec::with_capacity(usize::try_from(reservation).unwrap_or(0));
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(TransferFailure::from_body_reqwest)?
        {
            if (chunk.len() as u64) > maximum.saturating_sub(bytes.len() as u64) {
                return Err(BodyLimitExceeded.into());
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_authorities_paths_and_unpinned_epochs_are_refused() {
        for base in [
            "http://user:secret@localhost",
            "http://localhost/?token=secret",
            "file:///tmp/data",
            "http://localhost/#fragment",
        ] {
            assert!(Session::new(base, "bench", "child", "42").is_err());
        }
        assert!(Session::new("http://localhost", "bench", "child", "latest").is_err());
        let session = Session::new("http://localhost", "bench", "child", "42").unwrap();
        assert!(session.download("../secret", 1).is_err());
    }

    #[test]
    fn only_absent_or_exhausted_reads_are_unavailable_evidence() {
        let unavailable = [
            TransferFailure::Status(reqwest::StatusCode::NOT_FOUND),
            TransferFailure::Status(reqwest::StatusCode::SERVICE_UNAVAILABLE),
            TransferFailure::Transport {
                kind: "connect",
                retryable: true,
            },
        ];
        for failure in unavailable {
            let error = RetainedResultsError::classify(
                anyhow::Error::new(failure).context("read retained records"),
            );
            assert!(
                matches!(error, RetainedResultsError::Unavailable(_)),
                "{error}"
            );
            assert!(
                error.to_string().contains("read retained records"),
                "{error}"
            );
        }
        let refused = [
            anyhow::Error::new(TransferFailure::Status(reqwest::StatusCode::FORBIDDEN)),
            anyhow::Error::new(TransferFailure::Status(reqwest::StatusCode::FOUND)),
            anyhow::Error::new(TransferFailure::Transport {
                kind: "decode",
                retryable: false,
            }),
            anyhow::anyhow!("retained result listing does not match the pinned child epoch"),
        ];
        for error in refused {
            let error = RetainedResultsError::classify(error);
            assert!(matches!(error, RetainedResultsError::Refused(_)), "{error}");
        }
        assert!(matches!(
            RetainedResultsError::classify(
                anyhow::Error::new(BodyLimitExceeded).context("read retained records")
            ),
            RetainedResultsError::BodyLimitExceeded
        ));
    }
}
