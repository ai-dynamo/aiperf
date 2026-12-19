// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-side upload of one validated public report generation.
//!
//! The uploader is a data client, never a control channel: it reads only the
//! run root's `public/` subtree (bounded, no-follow), verifies those bytes
//! against the caller's already-validated pointer, and pushes the manifest
//! before its members. Uploads are idempotent by member digest — members the
//! service already holds are not re-sent — and a failure blocks neither the
//! seal nor any score; the controller retries the same
//! generation. The bearer token is read fresh from its explicit projected path
//! for every request; there is no ambient credential discovery.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use aiperf_eval::model::report::generation::{
    POINTER_SCHEMA, PublicMember, ReportGeneration, ReportPointer, is_sha256,
};

use crate::kube::deployment::results::auth::{MAX_TOKEN_BYTES, well_formed_token};
use crate::kube::deployment::results::key::{EvalKey, WRITER_EPOCH_HEADER};
use crate::kube::deployment::results::paths::{
    open_strict, read_projected, read_strict, snapshot_file,
};
use crate::kube::deployment::results::store::{MAX_MANIFEST_BYTES, digest};

/// Canonical projected results-token path mounted into native eval role pods
/// (volume `results-token`, audience `slot.results.audience`).
pub const RESULTS_TOKEN_PATH: &str = "/var/run/aiperf-eval/results-token/token";

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Upload destination run and the caller's claimed writer epoch. The service
/// binds the epoch claim to canonical status; a stale claim is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UploadTarget {
    /// Exact namespaced, UID-pinned eval run.
    pub eval: EvalKey,
    /// Claimed current writer epoch (`status.writerEpoch` at publication).
    pub writer_epoch: u64,
}

/// What an upload actually transferred; held entries were already stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UploadReport {
    /// SHA-256 of the exact uploaded manifest bytes.
    pub manifest_sha256: String,
    /// True when the service already held identical manifest bytes.
    pub manifest_held: bool,
    /// Members whose bytes were transferred by this upload.
    pub uploaded: Vec<PublicMember>,
    /// Members the service already held with identical digests.
    pub held: Vec<PublicMember>,
}

/// Upload failure classification for the writer's bounded retry policy.
#[derive(Debug, thiserror::Error)]
pub enum UploadError {
    /// A bounded public-generation read failed.
    #[error("eval public generation read failed: {0}")]
    Read(String),
    /// Public generation bytes do not match the validated pointer/manifest.
    #[error("eval public generation bytes fail their validated identity")]
    Identity,
    /// The upload was not admitted as the run's current writer.
    #[error("eval results upload was not admitted")]
    Refused,
    /// The service already holds contradictory immutable bytes; permanent.
    #[error("eval results service holds conflicting immutable generation bytes")]
    Conflict,
    /// The service rejected the bytes as structurally invalid; permanent.
    #[error("eval results service rejected the generation bytes")]
    Rejected,
    /// The service or path to it is unavailable; safe to retry unchanged.
    #[error("eval results service is unavailable; retry the same generation")]
    Unavailable,
}

impl UploadError {
    /// Whether the writer's bounded backoff may retry the identical upload.
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::Unavailable)
    }
}

/// HTTP client uploading digest-bound public generations to a results service.
#[derive(Clone, Debug)]
pub struct EvalResultsUploader {
    client: reqwest::Client,
    origin: url::Url,
    token_path: PathBuf,
}

impl EvalResultsUploader {
    /// Binds the admitted results origin and the explicit projected token
    /// path. The slot's `results.url` is an origin: it must be credential-free
    /// HTTP(S) with no query, fragment or non-root path — a configured path is
    /// refused, never silently discarded. Redirects are never followed and a
    /// loopback origin bypasses ambient proxies.
    ///
    /// An HTTPS origin verifies against the shared transport-SDK trust store
    /// (`aiperf_core::transport_sdk::tls::native_root_cert_store`), the same roots the
    /// inference transports use. `SSL_CERT_FILE`/`SSL_CERT_DIR` replace that
    /// store fail-closed, so a peer the override does not anchor fails the
    /// handshake before any request, and so before the bearer token is sent.
    /// An `http` origin has no handshake: its requests, bearer included, travel
    /// unencrypted.
    pub fn new(origin: &str, token_path: PathBuf) -> Result<Self, UploadError> {
        let origin = url::Url::parse(origin).map_err(|_| UploadError::Identity)?;
        if !matches!(origin.scheme(), "http" | "https")
            || origin.host_str().is_none()
            || !origin.username().is_empty()
            || origin.password().is_some()
            || origin.query().is_some()
            || origin.fragment().is_some()
            || origin.path() != "/"
        {
            return Err(UploadError::Identity);
        }
        let mut builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(REQUEST_TIMEOUT);
        let is_loopback = crate::kube::is_loopback_origin(&origin);
        if is_loopback {
            builder = builder.no_proxy();
        }
        builder = if is_loopback && origin.scheme() == "http" {
            // Plaintext loopback bypasses proxies and refuses redirects, so it
            // can never handshake: no store load, and no anchors at all.
            builder.tls_built_in_root_certs(false)
        } else {
            // A results service is not an endpoint: no `ssl_verify` opt-out
            // applies. A plaintext non-loopback origin keeps the policy because
            // an ambient HTTPS proxy is reached over TLS. reqwest refuses to
            // build if it cannot use this rustls policy, so a mismatch fails
            // closed instead of reverting to WebPKI.
            let tls = aiperf_core::transport_sdk::tls::client_config(
                true,
                vec![b"h2".to_vec(), b"http/1.1".to_vec()],
            );
            builder.use_preconfigured_tls((*tls).clone())
        };
        let client = builder.build().map_err(|_| UploadError::Unavailable)?;
        Ok(Self {
            client,
            origin,
            token_path,
        })
    }

    /// Reads the projected bearer token exactly, bounded and never trimmed.
    /// Only Kubernetes' internal `..data` rotation links beneath the pinned
    /// projection root are followed; escapes, absolute links and non-regular
    /// leaves refuse (see [`crate::kube::deployment::results::paths`]).
    fn token(&self) -> Result<String, UploadError> {
        let root = self.token_path.parent().ok_or(UploadError::Refused)?;
        let file_name = self
            .token_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or(UploadError::Refused)?;
        let bytes = read_projected(root, file_name, MAX_TOKEN_BYTES as u64)
            .map_err(|error| UploadError::Read(error.to_string()))?;
        let token = String::from_utf8(bytes).map_err(|_| UploadError::Refused)?;
        if !well_formed_token(&token) {
            return Err(UploadError::Refused);
        }
        Ok(token)
    }

    fn route(&self, target: &UploadTarget, generation: u64, suffix: &str) -> url::Url {
        let mut url = self.origin.clone();
        url.set_path(&format!(
            "api/v1/evals/{}/{}/{}/generations/{}{}",
            target.eval.namespace, target.eval.name, target.eval.uid, generation, suffix
        ));
        url
    }

    fn put(
        &self,
        url: url::Url,
        target: &UploadTarget,
        body: impl Into<reqwest::Body>,
    ) -> Result<reqwest::RequestBuilder, UploadError> {
        Ok(self
            .client
            .put(url)
            .header(
                reqwest::header::AUTHORIZATION,
                format!("Bearer {}", self.token()?),
            )
            .header(WRITER_EPOCH_HEADER, target.writer_epoch.to_string())
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .header(reqwest::header::ACCEPT_ENCODING, "identity")
            .body(body))
    }

    async fn send(
        &self,
        request: reqwest::RequestBuilder,
    ) -> Result<(reqwest::StatusCode, Vec<u8>), UploadError> {
        // Status/held responses are control documents: stream them bounded and
        // reject overflow instead of accumulating an unbounded body.
        const MAX_RESPONSE_BYTES: u64 = 1 << 20;
        let mut response = request.send().await.map_err(|error| {
            // Keep diagnostics useful without rendering peer-controlled
            // error text: even a source's Display can contain a reflected
            // bearer token (for example, HTTP/2 GOAWAY debug data).
            tracing::warn!(
                error = request_failure_category(&error),
                "eval results upload request failed"
            );
            UploadError::Unavailable
        })?;
        if response
            .content_length()
            .is_some_and(|length| length > MAX_RESPONSE_BYTES)
        {
            return Err(UploadError::Unavailable);
        }
        let status = response.status();
        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| UploadError::Unavailable)?
        {
            if (body.len() as u64) + chunk.len() as u64 > MAX_RESPONSE_BYTES {
                return Err(UploadError::Unavailable);
            }
            body.extend_from_slice(&chunk);
        }
        Ok((status, body))
    }

    fn classify(&self, status: reqwest::StatusCode) -> Result<(), UploadError> {
        if status.is_success() {
            return Ok(());
        }
        Err(match status {
            reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN => {
                UploadError::Refused
            }
            reqwest::StatusCode::CONFLICT => UploadError::Conflict,
            reqwest::StatusCode::UNPROCESSABLE_ENTITY | reqwest::StatusCode::BAD_REQUEST => {
                UploadError::Rejected
            }
            _ => UploadError::Unavailable,
        })
    }

    /// Tolerant held-state probe; the server's digest idempotency, not this
    /// probe, is the authority, so any probe failure degrades to a full push.
    async fn held_probe(
        &self,
        target: &UploadTarget,
        generation: u64,
    ) -> (Option<String>, BTreeMap<PublicMember, String>) {
        let request = self
            .client
            .get(self.route(target, generation, ""))
            .header(reqwest::header::ACCEPT_ENCODING, "identity");
        let Ok((status, body)) = self.send(request).await else {
            return (None, BTreeMap::new());
        };
        if !status.is_success() {
            return (None, BTreeMap::new());
        }
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&body) else {
            return (None, BTreeMap::new());
        };
        let manifest = value
            .get("manifestSha256")
            .and_then(serde_json::Value::as_str)
            .filter(|sha| is_sha256(sha))
            .map(str::to_owned);
        let mut members = BTreeMap::new();
        if let Some(map) = value.get("members").and_then(serde_json::Value::as_object) {
            for member in [PublicMember::ReportJson, PublicMember::ReportMarkdown] {
                let Some(entry) = map.get(member.filename()) else {
                    continue;
                };
                let held = entry.get("held").and_then(serde_json::Value::as_bool) == Some(true);
                let sha = entry.get("sha256").and_then(serde_json::Value::as_str);
                if held && let Some(sha) = sha.filter(|sha| is_sha256(sha)) {
                    members.insert(member, sha.to_owned());
                }
            }
        }
        (manifest, members)
    }

    /// Uploads one validated generation from its public directory. `public_dir`
    /// is the run root's `public/` subtree; nothing outside it is ever read.
    /// Ancestor symlinks are refused exactly as at publication time, and every
    /// member read is bounded and no-follow. The manifest is pushed first and
    /// fixes member identity; members already held at their manifest digest
    /// are skipped.
    pub async fn upload(
        &self,
        target: &UploadTarget,
        pointer: &ReportPointer,
        public_dir: &Path,
    ) -> Result<UploadReport, UploadError> {
        if pointer.schema != POINTER_SCHEMA || !is_sha256(&pointer.manifest_sha256) {
            return Err(UploadError::Identity);
        }
        let public_dir = std::path::absolute(public_dir)
            .map_err(|error| UploadError::Read(error.to_string()))?;
        for ancestor in public_dir.ancestors() {
            if std::fs::symlink_metadata(ancestor)
                .map_err(|error| UploadError::Read(error.to_string()))?
                .file_type()
                .is_symlink()
            {
                return Err(UploadError::Read(
                    "public generation ancestors must not be symlinks".to_owned(),
                ));
            }
        }
        if !std::fs::symlink_metadata(&public_dir)
            .map_err(|error| UploadError::Read(error.to_string()))?
            .is_dir()
        {
            return Err(UploadError::Read(
                "invalid public generation directory".to_owned(),
            ));
        }
        let manifest_bytes = read_strict(
            &public_dir,
            &["generations", &format!("{}.json", pointer.generation)],
            MAX_MANIFEST_BYTES,
        )
        .map_err(|error| UploadError::Read(error.to_string()))?;
        if digest(&manifest_bytes) != pointer.manifest_sha256 {
            return Err(UploadError::Identity);
        }
        let manifest: ReportGeneration =
            serde_json::from_slice(&manifest_bytes).map_err(|_| UploadError::Identity)?;
        if manifest.validate().is_err() || manifest.generation != pointer.generation {
            return Err(UploadError::Identity);
        }
        let mut members = Vec::with_capacity(manifest.projection.members.len());
        for (member, identity) in &manifest.projection.members {
            let directory = public_dir.clone();
            let expected = identity.clone();
            let file = tokio::task::spawn_blocking(move || {
                let file = open_strict(&directory, &["blobs", &expected.sha256])
                    .map_err(|error| UploadError::Read(error.to_string()))?;
                snapshot_file(file, &expected).map_err(|error| {
                    if error.kind() == std::io::ErrorKind::InvalidData {
                        UploadError::Identity
                    } else {
                        UploadError::Read(error.to_string())
                    }
                })
            })
            .await
            .map_err(|_| UploadError::Unavailable)??;
            members.push((*member, identity.clone(), file));
        }

        let (held_manifest, held_members) = self.held_probe(target, pointer.generation).await;
        let manifest_held = held_manifest.as_deref() == Some(pointer.manifest_sha256.as_str());
        if !manifest_held {
            let url = self.route(target, pointer.generation, "/manifest");
            let request = self.put(url, target, manifest_bytes)?;
            let (status, _) = self.send(request).await?;
            self.classify(status)?;
        }
        let mut uploaded = Vec::new();
        let mut held = Vec::new();
        for (member, identity, file) in members {
            if held_members.get(&member) == Some(&identity.sha256) {
                held.push(member);
                continue;
            }
            let url = self.route(
                target,
                pointer.generation,
                &format!("/members/{}", member.filename()),
            );
            let request = self
                .put(url, target, member_body(file, identity.bytes))?
                .header(reqwest::header::CONTENT_LENGTH, identity.bytes);
            let (status, _) = self.send(request).await?;
            self.classify(status)?;
            uploaded.push(member);
        }
        Ok(UploadReport {
            manifest_sha256: pointer.manifest_sha256.clone(),
            manifest_held,
            uploaded,
            held,
        })
    }
}

/// Only fixed allowlisted labels may reach the warning, never error text,
/// URLs, certificate contexts/names, or protocol diagnostics from the peer.
fn request_failure_category(error: &reqwest::Error) -> &'static str {
    if let Some(reason) = tls_failure_category(error) {
        reason
    } else if error.is_timeout() {
        "request timeout"
    } else if error.is_connect() {
        "connection failure"
    } else if error.is_body() {
        "request body failure"
    } else if error.is_request() {
        "request failure"
    } else {
        "transport failure"
    }
}

/// Inspect types only, with bounded work even for cyclic source chains. Stop at
/// rustls: unknown variants (including Other) and their contexts stay opaque.
fn tls_failure_category(error: &(dyn std::error::Error + 'static)) -> Option<&'static str> {
    let mut source = Some(error);
    for _ in 0..TLS_ERROR_CHAIN_DEPTH {
        let cause = source?;
        if let Some(tls) = cause.downcast_ref::<rustls::Error>() {
            return Some(match tls {
                rustls::Error::InvalidCertificate(rustls::CertificateError::UnknownIssuer) => {
                    "TLS certificate failure (UnknownIssuer)"
                }
                _ => "TLS failure",
            });
        }
        // io::Error::source() skips its custom inner error itself. Inspect
        // that value explicitly so tokio-rustls' certificate error is seen.
        source = cause
            .downcast_ref::<std::io::Error>()
            .and_then(std::io::Error::get_ref)
            .map(|inner| inner as &(dyn std::error::Error + 'static))
            .or_else(|| cause.source());
    }
    None
}

const TLS_ERROR_CHAIN_DEPTH: usize = 8;

fn member_body(file: std::fs::File, bytes: u64) -> reqwest::Body {
    let stream = futures::stream::try_unfold(
        (tokio::fs::File::from_std(file), bytes),
        |(mut file, remaining)| async move {
            use tokio::io::AsyncReadExt as _;
            if remaining == 0 {
                return Ok::<_, std::io::Error>(None);
            }
            let mut buffer = vec![0; remaining.min(64 * 1024) as usize];
            let count = file.read(&mut buffer).await?;
            if count == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            buffer.truncate(count);
            Ok(Some((buffer, (file, remaining - count as u64))))
        },
    );
    reqwest::Body::wrap_stream(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token_file() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("token"), "header.payload.signature").unwrap();
        dir
    }

    #[test]
    fn non_root_origin_paths_are_refused_not_discarded() {
        let tokens = token_file();
        assert!(
            EvalResultsUploader::new(
                "http://fixture-results.svc/prefix",
                tokens.path().join("token")
            )
            .is_err()
        );
        assert!(
            EvalResultsUploader::new("http://fixture-results.svc", tokens.path().join("token"))
                .is_ok()
        );
    }

    #[test]
    fn loopback_origins_match_the_probe_rule() {
        for origin in [
            "http://localhost:1",
            "http://LOCALHOST.:1",
            "http://127.0.0.2:1",
            "http://[::1]:1",
        ] {
            assert!(
                crate::kube::is_loopback_origin(&url::Url::parse(origin).unwrap()),
                "{origin}"
            );
        }
        for origin in [
            "http://localhost.example:1",
            "http://fixture-results.svc:1",
            "http://10.0.0.1:1",
        ] {
            assert!(
                !crate::kube::is_loopback_origin(&url::Url::parse(origin).unwrap()),
                "{origin}"
            );
        }
    }

    // A canary at every layer, with formatting traps stronger than a substring
    // assertion: no arbitrary Display or Debug may be invoked at all.
    struct Diagnostic {
        canary: &'static str,
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    }

    impl std::fmt::Display for Diagnostic {
        fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            panic!("must not format diagnostic payload: {}", self.canary);
        }
    }

    impl std::fmt::Debug for Diagnostic {
        fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            panic!("must not debug diagnostic payload");
        }
    }

    impl std::error::Error for Diagnostic {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.source
                .as_deref()
                .map(|source| source as &(dyn std::error::Error + 'static))
        }
    }

    fn diagnostic(source: Option<Box<dyn std::error::Error + Send + Sync>>) -> Diagnostic {
        Diagnostic {
            canary: "Bearer credential-canary https://user:password@results.invalid/private",
            source,
        }
    }

    #[test]
    fn diagnostic_sources_are_never_formatted_or_classified_by_text() {
        let leaf = diagnostic(None);
        assert_eq!(tls_failure_category(&leaf), None);
        let nested = diagnostic(Some(Box::new(diagnostic(Some(Box::new(
            std::io::Error::other("GOAWAY Bearer nested-credential-canary UnknownIssuer"),
        ))))));
        assert_eq!(tls_failure_category(&nested), None);
        assert_eq!(
            tls_failure_category(&std::io::Error::other(diagnostic(None))),
            None
        );
    }

    #[test]
    fn diagnostic_tls_labels_are_typed_and_opaque() {
        // Match tokio-rustls' actual IO wrapper, not just a direct source.
        let unknown_issuer = diagnostic(Some(Box::new(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            rustls::Error::InvalidCertificate(rustls::CertificateError::UnknownIssuer),
        ))));
        assert_eq!(
            tls_failure_category(&unknown_issuer),
            Some("TLS certificate failure (UnknownIssuer)")
        );
        for tls in [
            rustls::Error::General("Bearer tls-credential-canary UnknownIssuer".to_owned()),
            rustls::Error::Other(rustls::OtherError(std::sync::Arc::new(diagnostic(None)))),
            rustls::Error::InvalidCertificate(rustls::CertificateError::Other(rustls::OtherError(
                std::sync::Arc::new(diagnostic(None)),
            ))),
        ] {
            let wrapped = diagnostic(Some(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                tls,
            ))));
            assert_eq!(tls_failure_category(&wrapped), Some("TLS failure"));
        }
    }

    #[test]
    fn diagnostic_source_inspection_is_bounded() {
        #[derive(Debug)]
        struct Cycle;
        impl std::fmt::Display for Cycle {
            fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                panic!("must not format a cyclic source");
            }
        }
        impl std::error::Error for Cycle {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(self)
            }
        }
        assert_eq!(tls_failure_category(&Cycle), None);
        assert_eq!(tls_failure_category(&std::io::Error::other(Cycle)), None);
        let mut deep: Box<dyn std::error::Error + Send + Sync> = Box::new(
            rustls::Error::InvalidCertificate(rustls::CertificateError::UnknownIssuer),
        );
        for layer in 0..TLS_ERROR_CHAIN_DEPTH {
            assert_eq!(
                tls_failure_category(deep.as_ref()),
                Some("TLS certificate failure (UnknownIssuer)")
            );
            deep = if layer % 2 == 0 {
                Box::new(std::io::Error::new(std::io::ErrorKind::InvalidData, deep))
            } else {
                Box::new(diagnostic(Some(deep)))
            };
        }
        assert_eq!(tls_failure_category(deep.as_ref()), None);
    }

    #[test]
    fn diagnostic_reqwest_fallback_does_not_render_a_credential_url() {
        let error = reqwest::Client::new()
            .get("https://user:credential-canary@results.invalid/private")
            .header("invalid header name", "Bearer credential-canary")
            .build()
            .unwrap_err();
        assert_eq!(request_failure_category(&error), "transport failure");
    }
}
