// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Identity and verification for a distributed prepared-corpus artifact.
//!
//! The controller prepares the dataset once and publishes the whole portable
//! runtime snapshot; every worker group fetches that single artifact and
//! restores it instead of lowering the corpus itself. Nothing is partitioned —
//! each worker receives the entire corpus.
//!
//! This module owns both halves of that exchange. The *identity* half is what
//! the controller announces and what a worker must prove before it is allowed
//! to restore. The *client* half is [`fetch_prepared_corpus`]: it connects to
//! the run hub over HTTP/1.1, fetches and parses the announcement, retries an
//! unpublished corpus on the injected clock within one startup deadline, and
//! verifies the body. Only the body transfer itself is delegated to
//! [`crate::distributed::artifact_shipping`], which streams with bounded memory and an
//! atomic `.part` rename.
//!
//! # Fail closed
//!
//! Every mismatch here is a hard startup failure. There is deliberately no
//! fallback to local lowering, a stale cache, or a partially-verified archive:
//! silently re-lowering would turn a distribution fault into an invisible
//! per-pod rebuild, which is the exact cost this exists to remove.

use std::fmt;

/// Length of a BLAKE3 content digest in bytes.
const DIGEST_BYTES: usize = 32;

/// Why a worker refused a prepared-corpus artifact.
///
/// Each variant names a distinct fault so an operator can tell a truncated
/// transfer from a corrupted one without reading a log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreparedCorpusRefusal {
    /// The announced length and the received body disagree.
    LengthMismatch {
        /// Bytes the announcement declared.
        expected: u64,
        /// Bytes actually received.
        actual: u64,
    },
    /// The body does not hash to the announced digest.
    DigestMismatch,
    /// The archive is empty; a zero-length corpus is never valid.
    Empty,
}

impl fmt::Display for PreparedCorpusRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { expected, actual } => write!(
                formatter,
                "prepared corpus length mismatch: announced {expected} bytes, received {actual}"
            ),
            Self::DigestMismatch => {
                formatter.write_str("prepared corpus digest does not match the announcement")
            }
            Self::Empty => formatter.write_str("prepared corpus archive is empty"),
        }
    }
}

impl std::error::Error for PreparedCorpusRefusal {}

/// What the controller announces about the published prepared corpus.
///
/// A worker must bind both facts before restoring: the content digest
/// identifies *what* the bytes are and the length bounds the transfer.
///
/// There is deliberately no publication generation. The controller and every
/// worker group share no per-publication counter, so a generation could only ever
/// have been a constant that could not fail. Note what the digest does and does
/// not do: it binds the body to the announcement that described it, and it
/// distinguishes *different bytes*. It does not distinguish publications —
/// identical bytes republished under the same run have the same identity, and a
/// stale announcement paired with its matching archive still verifies, because the
/// receiver takes the digest from that same announcement. Publication-incarnation
/// binding remains absent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedCorpusIdentity {
    digest: [u8; DIGEST_BYTES],
    byte_len: u64,
}

impl PreparedCorpusIdentity {
    /// Announce an artifact from its bytes.
    ///
    /// The digest is computed here rather than accepted from a caller so an
    /// identity cannot disagree with the bytes it describes.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            digest: *blake3::hash(bytes).as_bytes(),
            byte_len: bytes.len() as u64,
        }
    }

    /// Declare an identity from the digest and length a peer announced.
    ///
    /// The values are *unverified* claims, taken as given. Used on the
    /// receiving side to express what a worker was told, so the announcement
    /// can be checked against the body that arrives.
    pub fn declare(digest: [u8; DIGEST_BYTES], byte_len: u64) -> Self {
        Self { digest, byte_len }
    }

    /// Lowercase `blake3:` digest of the compressed wire bytes, before decoding.
    pub fn digest(&self) -> String {
        format!("blake3:{}", blake3::Hash::from(self.digest).to_hex())
    }

    /// Raw digest bytes, for a caller that must carry them on the wire.
    pub fn digest_bytes(&self) -> [u8; DIGEST_BYTES] {
        self.digest
    }

    /// Announced archive length in bytes.
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Verify a received body against this identity.
    ///
    /// Length is checked before hashing so a truncated transfer is reported as
    /// truncation rather than as corruption.
    pub fn verify(&self, bytes: &[u8]) -> Result<(), PreparedCorpusRefusal> {
        if bytes.is_empty() {
            return Err(PreparedCorpusRefusal::Empty);
        }
        if bytes.len() as u64 != self.byte_len {
            return Err(PreparedCorpusRefusal::LengthMismatch {
                expected: self.byte_len,
                actual: bytes.len() as u64,
            });
        }
        if *blake3::hash(bytes).as_bytes() != self.digest {
            return Err(PreparedCorpusRefusal::DigestMismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataset_startup_budget_defaults_and_validates() {
        assert_eq!(startup_budget_seconds(None), 900);
        assert_eq!(startup_budget_seconds(Some("3600".to_owned())), 3600);
        for invalid in ["59", "86401", "not-a-number", "-1"] {
            assert_eq!(startup_budget_seconds(Some(invalid.to_owned())), 900);
        }
    }

    fn archive() -> Vec<u8> {
        b"prepared corpus archive bytes".to_vec()
    }

    #[test]
    fn a_matching_archive_verifies() {
        let bytes = archive();
        let identity = PreparedCorpusIdentity::from_bytes(&bytes);
        assert_eq!(identity.byte_len(), bytes.len() as u64);
        assert!(identity.digest().starts_with("blake3:"));
        assert_eq!(identity.verify(&bytes), Ok(()));
    }

    #[test]
    fn a_truncated_transfer_is_reported_as_length_not_corruption() {
        let bytes = archive();
        let identity = PreparedCorpusIdentity::from_bytes(&bytes);
        assert_eq!(
            identity.verify(&bytes[..bytes.len() - 1]),
            Err(PreparedCorpusRefusal::LengthMismatch {
                expected: bytes.len() as u64,
                actual: bytes.len() as u64 - 1,
            })
        );
    }

    #[test]
    fn same_length_different_content_is_a_digest_mismatch() {
        let bytes = archive();
        let identity = PreparedCorpusIdentity::from_bytes(&bytes);
        let mut corrupted = bytes.clone();
        corrupted[0] ^= 0xff;
        assert_eq!(
            identity.verify(&corrupted),
            Err(PreparedCorpusRefusal::DigestMismatch)
        );
    }

    #[test]
    fn an_empty_archive_is_refused_before_any_hashing() {
        let identity = PreparedCorpusIdentity::declare([0u8; DIGEST_BYTES], 0);
        assert_eq!(identity.verify(&[]), Err(PreparedCorpusRefusal::Empty));
    }

    #[test]
    fn a_declared_identity_is_checkable_against_a_body() {
        let bytes = archive();
        let published = PreparedCorpusIdentity::from_bytes(&bytes);
        let announced =
            PreparedCorpusIdentity::declare(published.digest_bytes(), published.byte_len());
        assert_eq!(announced.verify(&bytes), Ok(()));
    }
}

/// A published prepared-corpus artifact: its identity plus the immutable bytes.
///
/// The bytes are the zstd-compressed AIPRI snapshot the controller prepared. They
/// are held once and shared by reference on the hub so serving many worker
/// groups does not copy the corpus per request.
#[derive(Clone)]
pub struct PreparedCorpusArchive {
    identity: PreparedCorpusIdentity,
    bytes: std::sync::Arc<[u8]>,
    resolved_input_format: Option<String>,
    workload_kind: Option<aiperf_workloads::plan::CanonicalWorkloadKind>,
}

impl std::fmt::Debug for PreparedCorpusArchive {
    /// Identity and length only; the corpus bytes are never formatted.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedCorpusArchive")
            .field("identity", &self.identity)
            .field("bytes_len", &self.bytes.len())
            .field("resolved_input_format", &self.resolved_input_format)
            .field("workload_kind", &self.workload_kind)
            .finish()
    }
}

impl PreparedCorpusArchive {
    /// Publish an archive, deriving the identity from the bytes.
    pub fn publish(bytes: impl Into<std::sync::Arc<[u8]>>) -> Self {
        let bytes: std::sync::Arc<[u8]> = bytes.into();
        Self {
            identity: PreparedCorpusIdentity::from_bytes(&bytes),
            bytes,
            resolved_input_format: None,
            workload_kind: None,
        }
    }

    /// The announced identity of this artifact.
    pub fn identity(&self) -> &PreparedCorpusIdentity {
        &self.identity
    }

    /// The archive bytes exactly as they will be served and hashed.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Resolved loader format sealed into this prepared corpus, when known.
    #[must_use]
    pub fn resolved_input_format(&self) -> Option<&str> {
        self.resolved_input_format.as_deref()
    }

    /// Execution model sealed into this prepared corpus, when known.
    #[must_use]
    pub fn workload_kind(&self) -> Option<aiperf_workloads::plan::CanonicalWorkloadKind> {
        self.workload_kind
    }

    #[cfg(test)]
    pub(crate) fn with_resolved_input_format(mut self, format: &str) -> Self {
        self.resolved_input_format = Some(format.to_owned());
        self
    }
}

impl AsRef<[u8]> for PreparedCorpusArchive {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

#[cfg(test)]
mod archive_tests {
    use super::*;

    #[test]
    fn a_published_archive_verifies_against_its_own_identity() {
        let archive = PreparedCorpusArchive::publish(vec![7u8; 4096]);
        assert_eq!(archive.identity().byte_len(), 4096);
        assert_eq!(archive.identity().verify(archive.bytes()), Ok(()));
    }

    #[test]
    fn a_republished_artifact_has_a_different_identity_than_a_stale_one() {
        let stale = PreparedCorpusArchive::publish(vec![1u8; 32]);
        let republished = PreparedCorpusArchive::publish(vec![2u8; 32]);
        assert_ne!(stale.identity(), republished.identity());
        assert_eq!(
            stale.identity().verify(republished.bytes()),
            Err(PreparedCorpusRefusal::DigestMismatch)
        );
    }
}

impl PreparedCorpusArchive {
    /// Publish a prepared dataset snapshot as the corpus artifact.
    ///
    /// This is the producer seam: the runtime already materialises a
    /// `RuntimePreparedInputSnapshot` (see `crate::phase::precache`), so
    /// the corpus a worker restores is exactly that snapshot — the same validated
    /// lowering the run itself would have performed, encoded once.
    ///
    /// Fails closed on an empty or unencodable snapshot rather than publishing a
    /// corpus no worker could verify.
    pub fn from_prepared_input(
        snapshot: &crate::phase::precache::RuntimePreparedInputSnapshot,
    ) -> anyhow::Result<Self> {
        snapshot.validate_corpus()?;
        let bytes = snapshot
            .encode()
            .map_err(|error| anyhow::anyhow!("prepared corpus encode: {error}"))?;
        if bytes.is_empty() {
            anyhow::bail!("prepared corpus snapshot encoded to zero bytes");
        }
        let resolved_input_format = snapshot.resolved_input_format().map(str::to_owned);
        let workload_kind = snapshot.kind();
        let mut compressed = Vec::new();
        aiperf_workloads::precache::compress_delivery_snapshot(&bytes, &mut compressed)?;
        let mut archive = Self::publish(compressed);
        archive.resolved_input_format = resolved_input_format;
        archive.workload_kind = Some(workload_kind);
        Ok(archive)
    }
}

#[cfg(test)]
mod producer_tests {
    use super::*;

    // The snapshot codec is exercised by its owning crate; here we only need the
    // publish/verify seam to hold for real architecture.
    #[test]
    fn a_published_snapshot_round_trips_through_its_identity() {
        let archive = PreparedCorpusArchive::publish(vec![9u8; 128]);
        assert_eq!(archive.identity().verify(archive.bytes()), Ok(()));
        assert!(archive.identity().digest().starts_with("blake3:"));
    }
}

/// Restore a prepared corpus a worker fetched, refusing anything that does not
/// match the announcement.
///
/// This is the consumer seam. It is deliberately the only way a worker may
/// obtain a corpus through the distribution path: verification happens before
/// any decoding, and a refusal returns an error rather than falling back to
/// lowering the dataset locally. A worker that silently re-lowered would hide a
/// distribution fault behind the exact cost this path exists to remove.
pub fn restore_prepared_corpus(
    bytes: &[u8],
    identity: &PreparedCorpusIdentity,
) -> anyhow::Result<crate::phase::precache::RuntimePreparedInputSnapshot> {
    identity
        .verify(bytes)
        .map_err(|refusal| anyhow::anyhow!("refusing prepared corpus: {refusal}"))?;
    // Verify the exact transfer before spending resources on decompression. The
    // shared decoder independently caps output at 64 GiB and rejects bad frames.
    let decoded = aiperf_workloads::precache::decompress_delivery_snapshot(bytes)
        .map_err(|error| anyhow::anyhow!("refusing prepared corpus: {error}"))?;
    let snapshot = crate::phase::precache::RuntimePreparedInputSnapshot::decode(&decoded)
        .map_err(|error| anyhow::anyhow!("refusing prepared corpus: {error}"))?;
    snapshot
        .validate_corpus()
        .map_err(|error| anyhow::anyhow!("refusing prepared corpus: {error}"))?;
    Ok(snapshot)
}

#[cfg(test)]
mod consumer_tests {
    use super::*;

    #[test]
    fn a_corrupt_body_is_refused_before_decoding() {
        let archive = PreparedCorpusArchive::publish(vec![3u8; 64]);
        let mut corrupted = archive.bytes().to_vec();
        corrupted[0] ^= 0xff;
        let error = restore_prepared_corpus(&corrupted, archive.identity())
            .unwrap_err()
            .to_string();
        assert!(error.contains("refusing prepared corpus"), "{error}");
        assert!(error.contains("digest"), "{error}");
    }
}

/// Fetch the published prepared corpus from the run hub over HTTP.
///
/// This is the transport half of whole-corpus distribution: the controller
/// announces and serves one archive, and every worker group downloads that same
/// artifact instead of lowering the corpus itself. Cross-pod shared storage is
/// deliberately not used; each worker stages its own copy in pod-local storage.
///
/// The announcement is fetched first so the body can be checked against its
/// length and digest before decoding. A `503`/`404` announcement is retried with
/// 2/4/8-second capped backoff inside one configurable startup deadline. Other
/// failures never fall back to authored loading. `destination` must be inside a
/// caller-owned private pod-local staging directory; the verified snapshot is
/// returned decoded and the landed file is never reopened, so the caller may
/// delete the directory as soon as this returns. Backoff and the deadline run on
/// `clock`, with the operator's remote-download budget when rendered (900 seconds
/// otherwise). Transport memory is bounded by the shared receive channel; snapshot decoding
/// still materializes the complete verified archive.
pub async fn fetch_prepared_corpus(
    base_url: &str,
    destination: &std::path::Path,
    clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
) -> anyhow::Result<crate::phase::precache::RuntimePreparedInputSnapshot> {
    retry_until_published(clock, startup_deadline(), || {
        fetch_prepared_corpus_once(base_url, destination)
    })
    .await
}

/// Documents the remote-download allowance shared by dataset startup waits.
///
/// @env type: integer
/// @env default: 900 native; configured budget (default 3600) for operator/direct Kubernetes remote datasets
/// @env description: Seconds allowed for remote dataset preparation and prepared-corpus publication/fetch. Operator and direct Kubernetes rendering apply their configured budget (default 3600) to CONNECT, REGISTER and dataset waits for runs with a remote dataset; otherwise the native prepared-corpus default is 900 seconds. Valid values are 60 through 86400; malformed or out-of-range values keep the default.
pub const DATASET_DOWNLOAD_STARTUP_BUDGET_ENV: &str =
    "AIPERF_K8S_HEALTH_DATASET_DOWNLOAD_STARTUP_BUDGET_SECONDS";

/// One deadline covers publication waits, DNS, connect, headers and body.
fn startup_deadline() -> std::time::Duration {
    let value = aiperf_core::env::read_raw(DATASET_DOWNLOAD_STARTUP_BUDGET_ENV)
        .ok()
        .flatten();
    std::time::Duration::from_secs(startup_budget_seconds(value))
}

fn startup_budget_seconds(value: Option<String>) -> u64 {
    value
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|seconds| (60..=86400).contains(seconds))
        .unwrap_or(900)
}

const INITIAL_BACKOFF: std::time::Duration = std::time::Duration::from_secs(2);
const MAX_BACKOFF: std::time::Duration = std::time::Duration::from_secs(8);

fn duration_ns(duration: std::time::Duration) -> i64 {
    i64::try_from(duration.as_nanos()).unwrap_or(i64::MAX)
}

/// Run `attempt` until it stops reporting [`PreparedCorpusFetchError::NotPublished`],
/// backing off 2/4/8 seconds (capped) and bounding the whole retry by `deadline`.
///
/// Backoff and the deadline run on the injected `clock`, so the retry schedule
/// and expiry are exercised on a virtual timeline. Any other error, or success,
/// ends the retry immediately.
async fn retry_until_published<T, F, Fut>(
    clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
    deadline: std::time::Duration,
    mut attempt: F,
) -> anyhow::Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<T>>,
{
    aiperf_core::clock::timeout(clock, duration_ns(deadline), async {
        let mut delay = INITIAL_BACKOFF;
        loop {
            match attempt().await {
                Err(error)
                    if error.downcast_ref::<PreparedCorpusFetchError>()
                        == Some(&PreparedCorpusFetchError::NotPublished) =>
                {
                    clock.clone().sleep(duration_ns(delay)).await;
                    delay = (delay * 2).min(MAX_BACKOFF);
                }
                result => return result,
            }
        }
    })
    .await
    .map_err(|_| {
        anyhow::anyhow!(
            "prepared corpus startup exceeded {} seconds",
            deadline.as_secs()
        )
    })?
}

async fn fetch_prepared_corpus_once(
    base_url: &str,
    destination: &std::path::Path,
) -> anyhow::Result<crate::phase::precache::RuntimePreparedInputSnapshot> {
    use anyhow::Context;
    use http_body_util::{BodyExt, Empty, Limited};

    aiperf_core::config::model::runtime::prepared_corpus_authority(base_url)?;
    let uri: hyper::Uri = base_url
        .parse()
        .context("invalid prepared corpus base URL")?;
    let authority = uri
        .authority()
        .context("prepared corpus URL requires an authority")?;
    anyhow::ensure!(
        uri.scheme_str() == Some("http")
            && authority.port_u16().is_some()
            && !authority.as_str().contains('@')
            && uri.query().is_none()
            && uri.path() == "/dataset"
            && !base_url.contains('#'),
        "prepared corpus URL must be http://HOST:PORT/dataset without credentials, query or fragment"
    );
    let stream = tokio::net::TcpStream::connect(authority.as_str())
        .await
        .context("connecting to prepared corpus hub")?;
    let (mut sender, connection) =
        hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
            .await
            .context("prepared corpus HTTP handshake")?;
    // Abort the driver on every return path, including deadline cancellation.
    struct ConnectionTask(tokio::task::JoinHandle<()>);
    impl Drop for ConnectionTask {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
    let _connection = ConnectionTask(tokio::spawn(async move {
        let _ = connection.await;
    }));
    let request = |path: &str| {
        hyper::Request::builder()
            .uri(path)
            .header(hyper::header::HOST, authority.as_str())
            .body(Empty::<bytes::Bytes>::new())
    };
    let manifest = sender
        .send_request(request("/dataset/prepared")?)
        .await
        .context("requesting prepared corpus manifest")?;
    if matches!(
        manifest.status(),
        hyper::StatusCode::NOT_FOUND | hyper::StatusCode::SERVICE_UNAVAILABLE
    ) {
        return Err(PreparedCorpusFetchError::NotPublished.into());
    }
    anyhow::ensure!(
        manifest.status() == hyper::StatusCode::OK,
        "prepared corpus manifest returned {}",
        manifest.status()
    );
    let announcement = Limited::new(manifest.into_body(), 4096)
        .collect()
        .await
        .map_err(|_| anyhow::anyhow!("prepared corpus manifest exceeds limit or is unreadable"))?
        .to_bytes();
    #[derive(serde::Deserialize)]
    struct Announcement {
        digest: String,
        byte_len: u64,
    }
    let announcement: Announcement =
        serde_json::from_slice(&announcement).context("decoding prepared corpus manifest")?;
    anyhow::ensure!(
        announcement.byte_len > 0,
        "prepared corpus archive is empty"
    );
    let hex = announcement
        .digest
        .strip_prefix("blake3:")
        .context("prepared corpus manifest digest requires blake3: prefix")?;
    let hash = blake3::Hash::from_hex(hex).context("invalid prepared corpus digest")?;
    anyhow::ensure!(
        hex == hash.to_hex().as_str(),
        "prepared corpus digest must be canonical lowercase hex"
    );
    let identity = PreparedCorpusIdentity::declare(*hash.as_bytes(), announcement.byte_len);
    // Collecting the body does not prove the HTTP/1 driver has made its
    // dispatch slot reusable. Wait for that transition before the next request;
    // otherwise a healthy keep-alive connection can report `connection was not
    // ready` and permanently fail distributed preflight.
    sender
        .ready()
        .await
        .context("waiting for prepared corpus archive connection")?;
    let archive = sender
        .send_request(request("/dataset/prepared/archive")?)
        .await
        .context("requesting prepared corpus archive")?;
    anyhow::ensure!(
        archive.status() == hyper::StatusCode::OK,
        "prepared corpus archive returned {}",
        archive.status()
    );
    anyhow::ensure!(
        archive.headers().get(hyper::header::CONTENT_TYPE)
            == Some(&hyper::header::HeaderValue::from_static("application/zstd")),
        "prepared corpus archive must be application/zstd"
    );
    let content_length = archive
        .headers()
        .get(hyper::header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());
    anyhow::ensure!(
        content_length == Some(identity.byte_len()),
        "prepared corpus Content-Length does not match announcement"
    );
    anyhow::ensure!(
        !archive
            .headers()
            .contains_key(hyper::header::CONTENT_ENCODING),
        "prepared corpus archive must retain its announced wire bytes"
    );
    crate::distributed::artifact_shipping::receive_shipped_response(
        archive,
        destination,
        false,
        Some(identity.byte_len()),
        "prepared corpus",
        "prepared corpus",
        (),
    )
    .await?;
    let file = aiperf_core::fsio::artifact_file::open_no_follow(destination)
        .context("opening landed prepared corpus")?;
    tokio::task::spawn_blocking(move || {
        let bytes =
            aiperf_core::fsio::artifact_file::read_open_file_bounded(file, identity.byte_len())
                .context("reading landed prepared corpus")?;
        let started = std::time::Instant::now();
        let snapshot = restore_prepared_corpus(&bytes, &identity)?;
        tracing::info!(
            byte_len = identity.byte_len(),
            restore_seconds = started.elapsed().as_secs_f64(),
            "prepared corpus HTTP landing verified"
        );
        Ok(snapshot)
    })
    .await
    .context("joining prepared corpus verification")?
}

/// Why a prepared corpus could not be obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreparedCorpusFetchError {
    /// The controller has not published an archive yet; retry within a bounded
    /// window rather than treating this as a hard failure.
    NotPublished,
}

impl fmt::Display for PreparedCorpusFetchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPublished => formatter.write_str("prepared corpus is not published yet"),
        }
    }
}

impl std::error::Error for PreparedCorpusFetchError {}

#[cfg(test)]
mod http_fetch_tests {
    use super::*;
    use axum::{Router, routing::get};

    async fn serve(router: Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        (format!("http://{address}/dataset"), server)
    }

    #[tokio::test]
    async fn not_published_retains_its_type() {
        for status in [
            axum::http::StatusCode::NOT_FOUND,
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
        ] {
            let (base, server) =
                serve(Router::new().route("/dataset/prepared", get(move || async move { status })))
                    .await;
            let dir = tempfile::tempdir().unwrap();
            let error = fetch_prepared_corpus_once(&base, &dir.path().join("corpus"))
                .await
                .unwrap_err();
            assert_eq!(
                error.downcast_ref::<PreparedCorpusFetchError>(),
                Some(&PreparedCorpusFetchError::NotPublished)
            );
            assert!(!dir.path().join("corpus").exists());
            server.abort();
        }
    }

    async fn refuse(body: &'static [u8], announced: &'static [u8]) -> String {
        let identity = PreparedCorpusIdentity::from_bytes(announced);
        let manifest =
            serde_json::json!({"digest": identity.digest(), "byte_len": identity.byte_len()});
        let (base, server) = serve(
            Router::new()
                .route(
                    "/dataset/prepared",
                    get(move || {
                        let manifest = manifest.clone();
                        async move { axum::Json(manifest) }
                    }),
                )
                .route(
                    "/dataset/prepared/archive",
                    get(move || async move {
                        ([(hyper::header::CONTENT_TYPE, "application/zstd")], body)
                    }),
                ),
        )
        .await;
        let dir = tempfile::tempdir().unwrap();
        let error = fetch_prepared_corpus_once(&base, &dir.path().join("corpus"))
            .await
            .unwrap_err();
        server.abort();
        format!("{error:#}")
    }

    #[tokio::test]
    async fn refuses_length_and_digest_before_decode() {
        assert!(refuse(b"short", b"longer").await.contains("Content-Length"));
        assert!(refuse(b"wrong", b"right").await.contains("digest"));
        assert!(
            refuse(b"right", b"right")
                .await
                .contains("refusing prepared corpus")
        );
    }

    #[tokio::test]
    async fn streamed_manifest_reuses_the_connection_for_the_exact_archive() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let body = b"verified wire bytes, not a valid snapshot";
        let identity = PreparedCorpusIdentity::from_bytes(body);
        let manifest = serde_json::to_vec(&serde_json::json!({
            "digest": identity.digest(), "byte_len": identity.byte_len(),
        }))
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/dataset", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            for (path, content_type, bytes) in [
                ("/dataset/prepared", "application/json", manifest.as_slice()),
                (
                    "/dataset/prepared/archive",
                    "application/zstd",
                    body.as_slice(),
                ),
            ] {
                let mut request = Vec::new();
                while !request.ends_with(b"\r\n\r\n") {
                    request.push(stream.read_u8().await.unwrap());
                    assert!(request.len() <= 4096);
                }
                assert!(request.starts_with(format!("GET {path} HTTP/1.1\r\n").as_bytes()));
                stream.write_all(format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\r\n",
                    bytes.len(),
                ).as_bytes()).await.unwrap();
                // Separate the final body byte from the headers and earlier
                // chunks without relying on wall-clock delays.
                for chunk in bytes.chunks(7) {
                    stream.write_all(chunk).await.unwrap();
                    tokio::task::yield_now().await;
                }
            }
        });
        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("corpus.zst");
        let error = fetch_prepared_corpus_once(&base, &destination)
            .await
            .unwrap_err();
        if !format!("{error:#}").contains("refusing prepared corpus") {
            server.abort();
            panic!("archive transfer did not reach snapshot verification: {error:#}");
        }
        server.await.unwrap();
        assert_eq!(std::fs::read(destination).unwrap(), body);
        // Reaching decode rather than declaring success proves transfer and
        // identity verification completed, while the invalid snapshot still
        // refuses instead of falling back to authored loading.
    }

    #[tokio::test]
    async fn rejects_oversized_manifest() {
        let (base, server) =
            serve(Router::new().route("/dataset/prepared", get(|| async { "x".repeat(4097) })))
                .await;
        let dir = tempfile::tempdir().unwrap();
        let error = fetch_prepared_corpus_once(&base, &dir.path().join("corpus"))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("manifest exceeds limit"));
        server.abort();
    }

    #[tokio::test]
    async fn rejects_noncanonical_base_urls_without_connecting() {
        let dir = tempfile::tempdir().unwrap();
        for base in [
            "https://localhost:9/dataset",
            "http://user:password@localhost:9/dataset",
            "http://localhost:9/dataset?x=y",
            "http://localhost:9/dataset#fragment",
            "http://localhost:9/other",
        ] {
            assert!(
                fetch_prepared_corpus_once(base, &dir.path().join("corpus"))
                    .await
                    .is_err()
            );
        }
    }

    fn scripted_clock() -> std::rc::Rc<dyn aiperf_core::clock::Clock> {
        crate::distributed::paused_clock::PausedClock::new()
    }

    #[tokio::test(start_paused = true)]
    async fn a_retry_that_succeeds_on_the_second_attempt_waits_one_backoff() {
        let clock = scripted_clock();
        let calls = std::cell::Cell::new(0u32);
        let value = retry_until_published(&clock, startup_deadline(), || {
            calls.set(calls.get() + 1);
            let attempt = calls.get();
            async move {
                if attempt == 1 {
                    Err(PreparedCorpusFetchError::NotPublished.into())
                } else {
                    Ok(attempt)
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(value, 2);
        assert_eq!(calls.get(), 2);
        assert_eq!(clock.now_ns(), duration_ns(INITIAL_BACKOFF));
    }

    #[tokio::test(start_paused = true)]
    async fn backoff_doubles_and_caps_at_eight_seconds() {
        let clock = scripted_clock();
        let calls = std::cell::Cell::new(0u32);
        retry_until_published(&clock, startup_deadline(), || {
            calls.set(calls.get() + 1);
            let attempt = calls.get();
            async move {
                if attempt <= 5 {
                    Err(PreparedCorpusFetchError::NotPublished.into())
                } else {
                    Ok(())
                }
            }
        })
        .await
        .unwrap();
        // Waits of 2, 4, 8, 8, 8 seconds before the sixth attempt.
        assert_eq!(
            clock.now_ns(),
            duration_ns(std::time::Duration::from_secs(30))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_never_published_corpus_hits_the_deadline_on_the_clock() {
        let clock = scripted_clock();
        let calls = std::cell::Cell::new(0u32);
        let error = retry_until_published::<(), _, _>(&clock, startup_deadline(), || {
            calls.set(calls.get() + 1);
            async { Err(PreparedCorpusFetchError::NotPublished.into()) }
        })
        .await
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "prepared corpus startup exceeded 900 seconds"
        );
        assert!(calls.get() > 3, "retried {} times", calls.get());
        assert_eq!(clock.now_ns(), duration_ns(startup_deadline()));
    }

    #[tokio::test(start_paused = true)]
    async fn any_other_failure_is_returned_without_waiting() {
        let clock = scripted_clock();
        let calls = std::cell::Cell::new(0u32);
        let error = retry_until_published::<(), _, _>(&clock, startup_deadline(), || {
            calls.set(calls.get() + 1);
            async { Err(anyhow::anyhow!("digest mismatch")) }
        })
        .await
        .unwrap_err();
        assert_eq!(error.to_string(), "digest mismatch");
        assert_eq!(calls.get(), 1);
        assert_eq!(clock.now_ns(), 0);
    }
}
