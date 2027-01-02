// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resolve a remote `--input-file` reference into a local file the loaders read.
//!
//! The pipeline is the oracle's: parse the reference, check access, pin the
//! exact version, download into a content-addressed cache, and hand the loaders
//! a local path. A reference that names a repo or prefix must carry an
//! `aiperf.json` at its root; a reference that names one file may carry a
//! `<file>.aiperf.json` sidecar.
//!
//! Version pinning is content-addressed here: the cache entry is keyed by the
//! reference's canonical form and the downloaded bytes are recorded with their
//! sha256, which a manifest's declared digest is checked against. The entry also
//! records the HTTP validator (`ETag`/`Last-Modified`) the origin sent, so a
//! warm run revalidates with a conditional GET and serves the cached bytes on
//! `304 Not Modified` instead of transferring the object again. An origin that
//! sends no validator yields an unversioned entry, which is re-downloaded on
//! every run; a declared `sha256` remains the integrity gate either way.

use std::future::Future;
use std::path::Path;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use crate::dataset::fetch::DatasetFetcher;
use crate::dataset::fetch::HttpDatasetFetcher;
use bytes::Bytes;
use sha2::Digest;
use sha2::Sha256;

use crate::dataset::remote::error::RemoteError;
use crate::dataset::remote::error::RemoteErrorKind;
use crate::dataset::remote::error::RemoteStage;
use crate::dataset::remote::manifest::Manifest;
use crate::dataset::remote::manifest::ManifestKind;
use crate::dataset::remote::manifest::ROOT_MANIFEST_NAME;
use crate::dataset::remote::manifest::SIDECAR_SUFFIX;
use crate::dataset::remote::refs::RemoteRef;
use crate::dataset::remote::refs::ResolvedFile;
use crate::dataset::remote::refs::Scheme;
use crate::dataset::remote::remote_offline_requested;

/// Documents the production remote-reference cache root.
///
/// @env type: path
/// @env default: ~/.cache/aiperf/remote
/// @env description: Directory for HTTP(S), S3, and Hugging Face remote dataset downloads. A leading `~` is expanded against the process home directory. Unset or empty defaults to `~/.cache/aiperf/remote`. No automatic eviction is implemented — delete the directory to reclaim disk. The selected root and its ancestors must be trusted and non-replaceable.
pub const REMOTE_CACHE_DIR_ENV: &str = crate::dataset::remote_ref::cache::REMOTE_CACHE_DIR_ENV;

const RETRY_BACKOFF: [std::time::Duration; 2] = [
    std::time::Duration::from_secs(1),
    std::time::Duration::from_secs(2),
];

/// Documents the production remote-reference offline switch.
///
/// @env type: bool
/// @env default: false
/// @env description: Serve supported remote `--input-file` references from their verified local caches with no network access. A truthy value (`1`, `true`, `yes`, `on`) makes an uncached reference fail instead of downloading it. `HF_HUB_OFFLINE` also enables this policy.
pub const REMOTE_OFFLINE_ENV: &str = crate::dataset::remote::REMOTE_OFFLINE_ENV;

/// A remote reference whose bytes are present in the local cache.
#[derive(Clone, Debug)]
pub struct ResolvedInput {
    /// Local file or directory holding the data.
    pub local_path: PathBuf,
    /// Loader the manifest declares, when it declares one.
    pub format: Option<String>,
    /// The reference with credentials redacted and the pinned version attached.
    pub pinned_ref: String,
    /// The parsed manifest, when one was found.
    pub manifest: Option<Manifest>,
    /// Lowercase hex sha256 of the downloaded file. Empty for a directory.
    pub sha256: String,
    /// Whether `local_path` is a selected directory rather than one file.
    pub data_is_dir: bool,
    /// Manifest-less layout discovered during access, when any.
    pub layout: Option<String>,
    /// Origin version pinned during access.
    pub resolved_version: String,
    /// Every downloaded data file with its digest and size.
    pub files: Vec<ResolvedFile>,
    /// SHA-256 of the raw manifest bytes, when one was served.
    pub manifest_sha256: Option<String>,
    /// Timestamp presence decided from a pinned leading-byte sniff. `None`
    /// requires the caller to apply the same decision to the downloaded record.
    pub prefix_first_record_has_timestamp: Option<bool>,
}

/// Run constraints a manifest may require during the access stage.
///
/// `Debug` redacts URL userinfo and sensitive query values in `hf_endpoint`.
#[derive(Clone, Copy)]
pub struct ResolveConstraints<'a> {
    /// Selected endpoint descriptor ID, when the caller has selected one.
    pub endpoint_type: Option<&'a str>,
    /// Available context length, used for publisher shortfall warnings.
    pub max_context_length: Option<u64>,
    /// Installed AIPerf version checked against `requires.aiperf`.
    pub aiperf_version: &'a str,
    /// Whether the caller needs a pinned prefix timestamp verdict for schedule
    /// planning. Ordinary materialization leaves this off.
    pub sniff_first_record_timestamp: bool,
    /// Whether the profiling phase has an explicitly authored stop condition.
    /// A resolved dag_jsonl manifest refuses to download its corpus without it.
    pub authored_profiling_stop: bool,
    /// Exact version selected by an earlier access stage. A changed origin or
    /// cache entry fails instead of silently executing a different snapshot.
    pub expected_version: Option<&'a str>,
    /// Content digest selected by an earlier access stage, required for
    /// unversioned sources where equal `unversioned` labels prove nothing.
    pub expected_sha256: Option<&'a str>,
    /// Force verified-cache-only resolution without mutating process-global
    /// environment. Used by embed's cache-only acquisition policy.
    pub offline: bool,
    /// Host-selected remote cache root. `None` uses the documented ambient
    /// remote-cache default; an explicit host path is never replaced by it.
    pub cache_root: Option<&'a Path>,
    /// Hugging Face authority for this resolution. `None` captures `HF_ENDPOINT`
    /// once at the public resolver boundary. The value can carry URL
    /// credentials, so diagnostics show it redacted.
    pub hf_endpoint: Option<&'a str>,
    /// Whether an `http(s)://` download may attach the ambient `.netrc`
    /// Basic-auth credential. The native `--input-file` lane does, as the
    /// oracle's `trust_env=True` session did; hosted acquisition passes
    /// `false`, so `.netrc` is never consulted.
    pub ambient_netrc: bool,
}

impl std::fmt::Debug for ResolveConstraints<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Destructured exhaustively so a new field cannot silently skip this
        // redacting formatter.
        let Self {
            endpoint_type,
            max_context_length,
            aiperf_version,
            sniff_first_record_timestamp,
            authored_profiling_stop,
            expected_version,
            expected_sha256,
            offline,
            cache_root,
            hf_endpoint,
            ambient_netrc,
        } = self;
        formatter
            .debug_struct("ResolveConstraints")
            .field("endpoint_type", endpoint_type)
            .field("max_context_length", max_context_length)
            .field("aiperf_version", aiperf_version)
            .field("sniff_first_record_timestamp", sniff_first_record_timestamp)
            .field("authored_profiling_stop", authored_profiling_stop)
            .field("expected_version", expected_version)
            .field("expected_sha256", expected_sha256)
            .field("offline", offline)
            .field("cache_root", cache_root)
            .field(
                "hf_endpoint",
                &hf_endpoint.map(aiperf_core::model::exchange::redact::redact_url),
            )
            .field("ambient_netrc", ambient_netrc)
            .finish()
    }
}

impl Default for ResolveConstraints<'_> {
    fn default() -> Self {
        Self {
            endpoint_type: None,
            max_context_length: None,
            aiperf_version: env!("CARGO_PKG_VERSION"),
            sniff_first_record_timestamp: false,
            authored_profiling_stop: false,
            expected_version: None,
            expected_sha256: None,
            offline: false,
            cache_root: None,
            hf_endpoint: None,
            ambient_netrc: true,
        }
    }
}

#[derive(Clone, Debug)]
struct CacheContext {
    root: PathBuf,
    hf_endpoint: String,
}

impl CacheContext {
    #[cfg(test)]
    fn new(selected: Option<&Path>) -> Self {
        Self::with_endpoint(selected, "https://huggingface.co")
    }

    /// The endpoint digest that scopes every cache identity.
    ///
    /// Two endpoints can serve different bytes for the same repository, commit
    /// and path, so an identity that omits the authority would let one
    /// endpoint's metadata and payloads answer for another.
    fn endpoint_component(&self) -> String {
        crate::dataset::huggingface::hf_endpoint_cache_component(&self.hf_endpoint)
    }

    fn with_endpoint(selected: Option<&Path>, endpoint: &str) -> Self {
        let root = selected.map_or_else(cache_root, |path| {
            path.to_str().map_or_else(
                || path.to_path_buf(),
                aiperf_core::fsio::path::expand_home_tilde,
            )
        });
        Self {
            root,
            hf_endpoint: endpoint.to_owned(),
        }
    }

    fn root(&self) -> &Path {
        &self.root
    }
}

type PrefixReadFuture<'a> =
    Pin<Box<dyn Future<Output = Result<(Vec<u8>, bool, Option<String>), RemoteError>> + 'a>>;

/// Apply the oracle's escalating prefix decision without downloading the whole
/// object. The reader returns at most the requested bytes and whether the
/// object ended inside that range.
async fn sniff_first_record_with<'a, F>(
    filename: &str,
    mut read_prefix: F,
) -> Result<(Option<bool>, Option<String>), RemoteError>
where
    F: FnMut(u64) -> PrefixReadFuture<'a>,
{
    use crate::dataset::remote::sniff::{
        PREFIX_STEPS, is_columnar_filename, sniff_first_record_timestamp,
    };

    if is_columnar_filename(filename) {
        return Ok((None, None));
    }
    let mut version = None;
    for nbytes in PREFIX_STEPS {
        let (data, complete, response_version) = read_prefix(nbytes).await?;
        version = response_version;
        if data.len() as u64 > nbytes {
            return Ok((None, version));
        }
        if let Some(answer) = sniff_first_record_timestamp(&data, complete) {
            return Ok((Some(answer), version));
        }
        if complete {
            break;
        }
    }
    Ok((None, version))
}

/// Resolve `reference` to a local path, downloading it when the cache misses.
///
/// `authored_format` is the `--custom-dataset-type` value, if any. It must agree
/// with a manifest's declared `format`; a disagreement fails before anything is
/// downloaded.
///
/// # Errors
///
/// Returns [`RemoteError`] for an unsupported scheme, a malformed manifest, a
/// source that cannot be reached, or a digest mismatch.
pub async fn resolve_input_file(
    reference: &str,
    authored_format: Option<&str>,
) -> Result<ResolvedInput, RemoteError> {
    resolve_input_file_with_constraints(reference, authored_format, ResolveConstraints::default())
        .await
}

/// [`resolve_input_file`] with run constraints applied before materialization.
pub async fn resolve_input_file_with_constraints(
    reference: &str,
    authored_format: Option<&str>,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    resolve_with_fetcher_and_constraints(
        reference,
        authored_format,
        Arc::new(HttpDatasetFetcher::default().with_trust_env(constraints.ambient_netrc)),
        constraints,
    )
    .await
}

/// [`resolve_input_file`] with an injected fetcher, so tests can serve a trace
/// without a socket.
///
/// # Errors
///
/// Same as [`resolve_input_file`].
pub async fn resolve_with_fetcher(
    reference: &str,
    authored_format: Option<&str>,
    fetcher: Arc<dyn DatasetFetcher>,
) -> Result<ResolvedInput, RemoteError> {
    resolve_with_fetcher_and_constraints(
        reference,
        authored_format,
        fetcher,
        ResolveConstraints::default(),
    )
    .await
}

/// [`resolve_with_fetcher`] with run constraints applied before data download.
pub async fn resolve_with_fetcher_and_constraints(
    reference: &str,
    authored_format: Option<&str>,
    fetcher: Arc<dyn DatasetFetcher>,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    let hf_endpoint = constraints
        .hf_endpoint
        .map(str::to_owned)
        .unwrap_or_else(crate::dataset::loader::hugging_face_endpoint);
    let cache = CacheContext::with_endpoint(constraints.cache_root, &hf_endpoint);
    let parsed = RemoteRef::parse(reference).map_err(|error| {
        RemoteError::new(
            reference,
            RemoteErrorKind::NotFound,
            RemoteStage::Parse,
            error.what,
            "Pass an hf://, s3://, or https:// reference, or a local path",
        )
    })?;
    if let (Some(authored), Some(expected)) = (
        parsed.parsed().content_sha256.as_deref(),
        constraints.expected_sha256,
    ) && authored != expected
    {
        return Err(RemoteError::new(
            &parsed.display(),
            RemoteErrorKind::ChecksumMismatch,
            RemoteStage::Access,
            format!(
                "the reference pins sha256 {authored}, but the parent access stage selected {expected}"
            ),
            "Resolve the unpinned reference again to accept changed content",
        ));
    }
    // Establish cache authority before any origin client, credential lookup, or
    // network operation. Every later cache I/O still uses its own no-follow
    // descriptor traversal; this early open prevents an unsafe root from being
    // contacted only after S3/HF/HTTP has already disclosed a request.
    let _cache_root = open_trusted_cache_root(&cache, true)?;
    // S3/HF serialize resolution after their manifest format and stop checks,
    // so an unsettled DAG never takes the resolution lock or reads corpus bytes.
    // HTTP retains its existing post-manifest lock boundary.
    let resolved = if constraints.offline || remote_offline_requested() {
        resolve_offline(
            &cache,
            &parsed,
            authored_format,
            fetcher.as_ref(),
            constraints,
        )
        .await?
    } else {
        with_transient_retry(
            || {
                let parsed = parsed.clone();
                let fetcher = fetcher.clone();
                let cache = cache.clone();
                Box::pin(async move {
                    match parsed.scheme() {
                        Scheme::Https | Scheme::Http => {
                            resolve_http(
                                &cache,
                                &parsed,
                                authored_format,
                                fetcher.as_ref(),
                                constraints,
                            )
                            .await
                        }
                        Scheme::HuggingFace => {
                            resolve_hugging_face(
                                &cache,
                                &parsed,
                                authored_format,
                                fetcher.as_ref(),
                                constraints,
                            )
                            .await
                        }
                        Scheme::S3 => {
                            resolve_s3(&cache, &parsed, authored_format, constraints).await
                        }
                    }
                })
            },
            &RETRY_BACKOFF,
        )
        .await?
    };
    match parsed.scheme() {
        // HTTP parent pins belong to the concrete HEAD/cache/data authority in
        // each resolution path. The exported data validator may intentionally
        // be unversioned when a compatible Last-Modified GET omits its length.
        Scheme::Http | Scheme::Https => {}
        Scheme::HuggingFace | Scheme::S3 => verify_version_pin(
            &parsed.display(),
            constraints.expected_version,
            &resolved.resolved_version,
        )?,
    }
    verify_expected_content_pin(
        &parsed.display(),
        constraints.expected_sha256,
        &resolved.sha256,
    )?;
    Ok(resolved)
}

/// Enforce an earlier access-stage version without exposing the authored URL.
fn verify_version_pin(
    display: &str,
    expected: Option<&str>,
    actual: &str,
) -> Result<(), RemoteError> {
    let Some(expected) = expected else {
        return Ok(());
    };
    if expected == actual {
        return Ok(());
    }
    Err(RemoteError::new(
        display,
        RemoteErrorKind::NotFound,
        RemoteStage::Materialize,
        format!(
            "the remote source changed after its version was pinned: expected {expected}, got {actual}"
        ),
        "Run again to pin the new version",
    ))
}

fn verify_http_version_pin(
    display: &str,
    expected: Option<&str>,
    actual: &str,
) -> Result<(), RemoteError> {
    let Some(expected) = expected else {
        return Ok(());
    };
    let equivalent = match (expected.strip_prefix("etag:"), actual.strip_prefix("etag:")) {
        (Some(expected), Some(actual)) => {
            expected.trim_start_matches("W/") == actual.trim_start_matches("W/")
        }
        _ => match (expected.strip_prefix("lm:"), actual.strip_prefix("lm:")) {
            (Some(expected), Some(actual)) => {
                let (expected_date, expected_length) =
                    expected.rsplit_once('|').unwrap_or((expected, ""));
                let (actual_date, actual_length) = actual.rsplit_once('|').unwrap_or((actual, ""));
                expected_date == actual_date
                    && !expected_length.is_empty()
                    && (actual_length.is_empty() || expected_length == actual_length)
            }
            _ => expected == actual,
        },
    };
    if equivalent {
        return Ok(());
    }
    Err(RemoteError::new(
        display,
        RemoteErrorKind::NotFound,
        RemoteStage::Materialize,
        format!(
            "the remote source changed after its version was pinned: expected {expected}, got {actual}"
        ),
        "Run again to pin the new version",
    ))
}

fn verify_http_access_version(
    display: &str,
    expected: &str,
    actual: &str,
) -> Result<(), RemoteError> {
    let equivalent = match (expected.strip_prefix("etag:"), actual.strip_prefix("etag:")) {
        (Some(expected), Some(actual)) => {
            expected.trim_start_matches("W/") == actual.trim_start_matches("W/")
        }
        _ => match (expected.strip_prefix("lm:"), actual.strip_prefix("lm:")) {
            (Some(expected), Some(actual)) => {
                let (expected_date, expected_length) =
                    expected.rsplit_once('|').unwrap_or((expected, ""));
                let (actual_date, actual_length) = actual.rsplit_once('|').unwrap_or((actual, ""));
                expected_date == actual_date
                    && (expected_length.is_empty()
                        || actual_length.is_empty()
                        || expected_length == actual_length)
            }
            _ => expected == actual,
        },
    };
    if equivalent {
        return Ok(());
    }
    Err(RemoteError::new(
        display,
        RemoteErrorKind::NotFound,
        RemoteStage::Materialize,
        format!(
            "the remote source changed after its version was pinned: expected {expected}, got {actual}"
        ),
        "Run again to pin the new version",
    ))
}

fn verify_expected_content_pin(
    display: &str,
    expected: Option<&str>,
    actual: &str,
) -> Result<(), RemoteError> {
    let Some(expected) = expected else {
        return Ok(());
    };
    if expected == actual {
        return Ok(());
    }
    Err(RemoteError::new(
        display,
        RemoteErrorKind::NotFound,
        RemoteStage::Materialize,
        format!(
            "the remote content changed after it was pinned: expected sha256 {expected}, got {actual}"
        ),
        "Run again to pin the new content",
    ))
}

async fn with_transient_retry<T, F, Fut>(
    mut operation: F,
    backoff: &[std::time::Duration],
) -> Result<T, RemoteError>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, RemoteError>>,
{
    for (attempt, delay) in backoff.iter().enumerate() {
        match operation().await {
            Err(error)
                if error.kind.is_retryable()
                    && !error.what.contains(DOWNLOAD_LOCK_TIMEOUT_MESSAGE) =>
            {
                tracing::warn!(
                    attempt = attempt + 1,
                    total = backoff.len() + 1,
                    delay_seconds = delay.as_secs(),
                    error = %error,
                    "remote dataset resolution failed transiently and will be retried"
                );
                tokio::time::sleep(*delay).await;
            }
            result => return result,
        }
    }
    // The final attempt has no backoff left, so its result is returned as is.
    operation().await
}

async fn resolve_offline(
    cache: &CacheContext,
    reference: &RemoteRef,
    authored_format: Option<&str>,
    fetcher: &dyn DatasetFetcher,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    match reference.scheme() {
        Scheme::Http | Scheme::Https => {
            resolve_http_offline(cache, reference, authored_format, constraints).await
        }
        Scheme::HuggingFace => {
            resolve_hugging_face_offline(cache, reference, authored_format, fetcher, constraints)
                .await
        }
        Scheme::S3 => resolve_s3_offline(cache, reference, authored_format, constraints).await,
    }
}

fn s3_pinned_ref(
    reference: &RemoteRef,
    resolved_version: Option<&str>,
    object_key: Option<&str>,
) -> String {
    let canonical = reference.canonical();
    let canonical_base = canonical
        .split_once(['?', '#'])
        .map_or(canonical.as_str(), |(base, _)| base);
    let base = object_key.map_or_else(
        || canonical_base.to_owned(),
        |object_key| format!("s3://{}/{object_key}", reference.parsed().location),
    );
    let version = resolved_version.unwrap_or("unversioned");
    if let Some(version) = version.strip_prefix("v:") {
        return format!(
            "{base}?versionId={}",
            crate::dataset::remote::refs::percent_encode(version)
        );
    }
    format!(
        "{base}#{}",
        crate::dataset::remote::refs::percent_encode(version)
    )
}

fn offline_error(display: &str, what: &str) -> RemoteError {
    RemoteError::new(
        display,
        RemoteErrorKind::NotFound,
        RemoteStage::Access,
        format!("offline mode is on and {what}"),
        format!("Run once with network access, or unset {REMOTE_OFFLINE_ENV} / HF_HUB_OFFLINE"),
    )
}

async fn resolve_s3_offline(
    cache: &CacheContext,
    reference: &RemoteRef,
    authored_format: Option<&str>,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    let display = reference.display();
    let canonical = reference.canonical();
    let requested_revision = reference
        .parsed()
        .revision
        .as_ref()
        .map(|revision| format!("v:{revision}"));
    let authored_pin = reference
        .parsed()
        .list_pin
        .as_deref()
        .or(requested_revision.as_deref());
    if let (Some(expected), Some(authored)) = (constraints.expected_version, authored_pin) {
        verify_version_pin(&display, Some(expected), authored)?;
    }
    let requested_pin = authored_pin.or(constraints.expected_version);
    let key = match requested_pin {
        Some(expected) => format!("{canonical}@{expected}"),
        None => read_latest_s3_version(cache, &canonical)
            .await?
            .ok_or_else(|| {
                if reference.parsed().revision.is_some() {
                    RemoteError::new(
                        &display,
                        RemoteErrorKind::RevisionNotFound,
                        RemoteStage::Access,
                        "the requested S3 object version is not present in the local cache",
                        "Run once with network access to pin that version",
                    )
                } else {
                    offline_error(&display, "no S3 version is present in the local cache")
                }
            })?,
    };
    let cached = read_s3_cache_entry(cache, &key, &canonical)
        .await?
        .ok_or_else(|| {
            if reference.parsed().revision.is_some() {
                RemoteError::new(
                    &display,
                    RemoteErrorKind::RevisionNotFound,
                    RemoteStage::Access,
                    "the requested S3 object version is not present in the local cache",
                    "Run once with network access to pin that version",
                )
            } else {
                offline_error(&display, "its S3 cache entry is missing")
            }
        })?;
    let manifest = match cached.sidecar.as_ref() {
        Some(manifest_file) => {
            let path = sidecar_path(cache, &key, &manifest_file.sha256);
            let bytes = read_verified_cached_file(cache, &path, manifest_file, &display)
                .await
                .ok_or_else(|| offline_error(&display, "its cached S3 manifest is invalid"))?;
            let kind = if cached.root_manifest {
                ManifestKind::Root
            } else {
                ManifestKind::Sidecar
            };
            Some(Manifest::parse(&bytes, kind, &display)?)
        }
        None => None,
    };
    let format = if manifest.is_some() {
        reconcile_format(&display, authored_format, manifest.as_ref())?
    } else {
        match (
            authored_format
                .filter(|value| !value.is_empty())
                .map(aiperf_core::registry::registry_id::normalize_ident),
            cached
                .format
                .as_deref()
                .map(aiperf_core::registry::registry_id::normalize_ident),
        ) {
            (Some(authored), Some(cached)) if authored != cached => {
                return Err(RemoteError::new(
                    &display,
                    RemoteErrorKind::Incompatible,
                    RemoteStage::Access,
                    format!(
                        "the cached format is '{cached}', but --custom-dataset-type is '{authored}'"
                    ),
                    "Pass the cached format or drop --custom-dataset-type",
                ));
            }
            (authored, cached) => authored.or(cached),
        }
    };
    enforce_remote_graph_execution(&display, format.as_deref(), &constraints)?;
    check_constraints(&display, manifest.as_ref(), constraints)?;
    let pinned_ref = s3_pinned_ref(
        reference,
        cached.resolved_version.as_deref(),
        cached.object_key.as_deref(),
    );
    if let Some(directory) = cached.directory.as_ref() {
        let manifest_target = manifest.as_ref().map_or_else(
            || directory.target.clone(),
            |manifest| {
                join_repo_path(
                    reference.parsed().path.as_deref().unwrap_or_default(),
                    manifest.path.as_deref().unwrap_or_default(),
                )
            },
        );
        if directory.target != manifest_target {
            return Err(unsafe_cache(
                Path::new(&directory.target),
                "the cached S3 directory target does not match the verified root manifest",
            ));
        }
        for file in &directory.files {
            if !is_safe_repo_path(&file.path) {
                return Err(unsafe_cache(
                    Path::new(&file.path),
                    "the cached S3 directory contains an unsafe object key",
                ));
            }
            let path = data_path(cache, &key, &file.path, &file.file.sha256);
            if !verify_cached_file(cache, &path, &file.file, &display).await {
                return Err(offline_error(
                    &display,
                    "a cached S3 directory file is missing or invalid",
                ));
            }
        }
        let first = &directory.files[0];
        let root = snapshot_root(
            &data_path(cache, &key, &first.path, &first.file.sha256),
            &first.path,
            &display,
        )?;
        return Ok(ResolvedInput {
            local_path: root.join(&directory.target),
            format,
            pinned_ref,
            manifest,
            sha256: String::new(),
            data_is_dir: true,
            layout: None,
            resolved_version: cached
                .resolved_version
                .clone()
                .unwrap_or_else(|| "unversioned".to_owned()),
            files: directory
                .files
                .iter()
                .map(|file| ResolvedFile {
                    path: file.path.clone(),
                    sha256: file.file.sha256.clone(),
                    size_bytes: file.file.size_bytes,
                })
                .collect(),
            manifest_sha256: cached.sidecar.as_ref().map(|file| file.sha256.clone()),
            prefix_first_record_has_timestamp: None,
        });
    }
    let key_path = cached
        .object_key
        .as_deref()
        .or(reference.parsed().path.as_deref())
        .unwrap_or_default();
    let local_path = data_path(cache, &key, file_repo_name(key_path), &cached.data.sha256);
    if !verify_cached_file(cache, &local_path, &cached.data, &display).await {
        return Err(offline_error(
            &display,
            "its cached S3 object is missing or invalid",
        ));
    }
    Ok(ResolvedInput {
        local_path,
        format,
        pinned_ref,
        manifest,
        sha256: cached.data.sha256.clone(),
        data_is_dir: false,
        layout: None,
        resolved_version: cached
            .resolved_version
            .clone()
            .unwrap_or_else(|| "unversioned".to_owned()),
        files: vec![ResolvedFile {
            path: file_repo_name(key_path).to_owned(),
            sha256: cached.data.sha256.clone(),
            size_bytes: cached.data.size_bytes,
        }],
        manifest_sha256: cached.sidecar.as_ref().map(|file| file.sha256.clone()),
        prefix_first_record_has_timestamp: None,
    })
}

async fn resolve_http_offline(
    cache: &CacheContext,
    reference: &RemoteRef,
    authored_format: Option<&str>,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    let display = reference.display();
    let mut key = reference.canonical();
    let parsed_url = url::Url::parse(reference.parsed().location.as_str()).ok();
    let name = file_name_of(parsed_url.as_ref());
    // Offline reads use the same per-reference custody as online publication;
    // no origin retry can multiply this one lock budget.
    let _download_lock = acquire_download_lock(cache, &key).await?;
    let mut cached = read_cache_entry(cache, &key).await?;
    if cached.is_none() && reference.parsed().content_sha256.is_some() {
        // A wrong public digest is a different cache key. Look up the same
        // origin without its fragment so the digest gate can report the actual
        // mismatch instead of disguising it as an offline cache miss.
        let unpinned = RemoteRef::parse(&reference.parsed().location).map_err(|error| {
            RemoteError::new(
                &display,
                RemoteErrorKind::NotFound,
                RemoteStage::Parse,
                error.what,
                "Resolve the HTTP reference again",
            )
        })?;
        key = unpinned.canonical();
        cached = read_cache_entry(cache, &key).await?;
    }
    let cached = cached.ok_or_else(|| offline_error(&display, "it is not in the local cache"))?;
    let manifest = match cached.sidecar.as_ref() {
        Some(sidecar) => {
            let path = sidecar_path(cache, &key, &sidecar.sha256);
            let bytes = read_verified_cached_file(cache, &path, sidecar, &display)
                .await
                .ok_or_else(|| {
                    offline_error(&display, "its cached sidecar is missing or invalid")
                })?;
            Some(Manifest::parse(&bytes, ManifestKind::Sidecar, &display)?)
        }
        None => None,
    };
    let format = reconcile_format(&display, authored_format, manifest.as_ref())?;
    enforce_remote_graph_execution(&display, format.as_deref(), &constraints)?;
    check_constraints(&display, manifest.as_ref(), constraints)?;
    let local_path = data_path(cache, &key, &name, &cached.data.sha256);
    if !verify_cached_file(cache, &local_path, &cached.data, &display).await {
        return Err(offline_error(
            &display,
            "its cached bytes are missing or do not match their recorded digest",
        ));
    }
    verify_content_pin(
        &display,
        reference.parsed().content_sha256.as_deref(),
        &cached.data.sha256,
    )?;
    verify_http_version_pin(
        &display,
        constraints.expected_version,
        cached.data.validator.as_deref().unwrap_or("unversioned"),
    )?;
    Ok(ResolvedInput {
        local_path,
        format,
        pinned_ref: pinned_http_ref(&display, &cached.data.sha256),
        manifest,
        sha256: cached.data.sha256.clone(),
        data_is_dir: false,
        layout: None,
        resolved_version: cached
            .data
            .validator
            .clone()
            .unwrap_or_else(|| "unversioned".to_owned()),
        files: vec![ResolvedFile {
            path: name,
            sha256: cached.data.sha256.clone(),
            size_bytes: cached.data.size_bytes,
        }],
        manifest_sha256: cached.sidecar.as_ref().map(|file| file.sha256.clone()),
        prefix_first_record_has_timestamp: None,
    })
}

async fn resolve_http(
    cache: &CacheContext,
    reference: &RemoteRef,
    authored_format: Option<&str>,
    fetcher: &dyn DatasetFetcher,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    // One redaction for the whole resolve: the display is the credential-free
    // spelling every diagnostic and the pinned reference use, and computing it
    // once keeps the regex passes out of the sidecar probe.
    let display = reference.display();
    // `parse_http` already validates the reference. The `Option` retains
    // a `file_name_of` fallback for a value reaching this point without parsing.
    let location = reference.parsed().location.as_str();
    let parsed_url = url::Url::parse(location).ok();
    let key = reference.canonical();
    let name = file_name_of(parsed_url.as_ref());
    // The first entry read supplies cached sidecar and access metadata. Unsafe
    // cache authority fails immediately; an individual unusable entry is
    // reported only after the manifest's authored-format and compatibility
    // gates.
    let (cached, cache_error) = match read_cache_entry(cache, &key).await {
        Ok(cached) => (cached, None),
        Err(error) if error.kind == RemoteErrorKind::UnsafePath => return Err(error),
        Err(error) => (None, Some(error)),
    };
    // Pin the representation before a sidecar or data body is accepted. HEAD
    // uses the same credential authority as every later data request.
    let authority = fetcher
        .fetch_metadata(location, None)
        .await
        .map_err(|error| http_error(&display, error))?;
    // The parent exports the data validator, not access-only version evidence.
    // An unversioned parent therefore delegates to GET identity plus the content
    // digest: HEAD or a range fallback may carry a length the streamed GET lacks.
    if constraints.expected_version != Some("unversioned")
        && let Some(validator) = authority.validator.as_deref()
    {
        verify_http_version_pin(&display, constraints.expected_version, validator)?;
    }
    // The sidecar and the format agreement are decided before the data is
    // fetched, so a disagreeing --custom-dataset-type fails without downloading
    // a multi-gigabyte trace.
    let sidecar = sidecar_manifest(
        cache,
        reference,
        &display,
        fetcher,
        &key,
        cached.as_ref().and_then(|entry| entry.sidecar.as_ref()),
    )
    .await?;
    let manifest = sidecar.manifest;
    let format = reconcile_format(&display, authored_format, manifest.as_ref())?;
    enforce_remote_graph_execution(&display, format.as_deref(), &constraints)?;
    check_constraints(&display, manifest.as_ref(), constraints)?;
    if let Some(error) = cache_error {
        return Err(error);
    }
    // Format and compatibility failures precede lock acquisition, while every
    // sidecar/data publication remains serialized against competing resolves.
    let _download_lock = acquire_download_lock(cache, &key).await?;
    if let Some((file, bytes)) = sidecar.file.as_ref().zip(sidecar.pending_bytes.as_ref()) {
        write_atomically(cache, &sidecar_path(cache, &key, &file.sha256), bytes).await?;
    }
    let sidecar = sidecar.file;
    let (prefix_first_record_has_timestamp, defer_to_materialized) =
        if constraints.sniff_first_record_timestamp {
            let (verdict, sniff_version) = sniff_first_record_with(&name, |nbytes| {
                let display = display.clone();
                Box::pin(async move {
                    let outcome = fetcher
                        .fetch_prefix_once(location, "", None, nbytes)
                        .await
                        .map_err(|error| http_error(&display, error))?;
                    let complete = outcome
                        .bytes
                        .as_ref()
                        .is_some_and(|bytes| (bytes.len() as u64) < nbytes);
                    Ok((
                        outcome.bytes.unwrap_or_default().to_vec(),
                        complete,
                        outcome.version,
                    ))
                })
            })
            .await?;
            match (authority.version.as_deref(), sniff_version.as_deref()) {
                (Some(expected), Some(actual)) => {
                    verify_http_access_version(&display, expected, actual)?;
                    (verdict, false)
                }
                (None, None) => (None, true),
                _ => (None, false),
            }
        } else {
            (None, false)
        };
    // Re-read after access so the conditional request uses the entry's current
    // validator and verified bytes. The per-resolution download lock prevents a
    // competing local writer from interleaving this read with the fetch.
    let cached = read_cache_entry(cache, &key).await?;
    let context = HttpDataContext {
        cache,
        location,
        display: &display,
        fetcher,
        key: &key,
        name: &name,
        cached: cached.as_ref(),
        manifest: manifest.as_ref(),
        required_sha256: reference.parsed().content_sha256.as_deref(),
        expected_version: constraints.expected_version,
        expected_sha256: constraints.expected_sha256,
        authority_validator: authority.validator.as_deref(),
        access_version: authority.version.as_deref(),
    };
    let fresh_hit = verified_fresh_http_entry(context).await?;
    let (local_path, data) = if let Some(hit) = fresh_hit {
        hit
    } else {
        fetch_data(context).await?
    };
    let entry = CacheEntry {
        canonical: None,
        object_key: None,
        data: data.clone(),
        sidecar,
        pinned_ref: None,
        resolved_version: None,
        format: None,
        root_manifest: false,
        directory: None,
    };
    // A validated warm hit changes nothing, so the metadata is not rewritten:
    // the resolve's job is the local file, and a redundant write would make the
    // repeat path pay for the cache it just used.
    if cached.as_ref() != Some(&entry) {
        write_cache_entry(cache, &key, &entry).await?;
    }
    let prefix_first_record_has_timestamp = if prefix_first_record_has_timestamp.is_none()
        && defer_to_materialized
    {
        use crate::dataset::remote::sniff::{
            PREFIX_STEPS, is_columnar_filename, sniff_first_record_timestamp,
        };
        if is_columnar_filename(&name) {
            None
        } else {
            let limit = PREFIX_STEPS.last().copied().unwrap_or(0);
            read_cached_prefix(cache, &local_path, &data, limit)
                .await
                .and_then(|bytes| sniff_first_record_timestamp(&bytes, data.size_bytes <= limit))
        }
    } else {
        prefix_first_record_has_timestamp
    };
    Ok(ResolvedInput {
        local_path,
        format,
        pinned_ref: pinned_http_ref(&display, &data.sha256),
        manifest,
        sha256: data.sha256.clone(),
        data_is_dir: false,
        layout: None,
        resolved_version: data
            .validator
            .clone()
            .unwrap_or_else(|| "unversioned".to_owned()),
        files: vec![ResolvedFile {
            path: name,
            sha256: data.sha256.clone(),
            size_bytes: data.size_bytes,
        }],
        manifest_sha256: entry.sidecar.as_ref().map(|file| file.sha256.clone()),
        prefix_first_record_has_timestamp,
    })
}

#[derive(Clone, Copy)]
struct HttpDataContext<'a> {
    cache: &'a CacheContext,
    location: &'a str,
    display: &'a str,
    fetcher: &'a dyn DatasetFetcher,
    key: &'a str,
    name: &'a str,
    cached: Option<&'a CacheEntry>,
    manifest: Option<&'a Manifest>,
    required_sha256: Option<&'a str>,
    expected_version: Option<&'a str>,
    expected_sha256: Option<&'a str>,
    authority_validator: Option<&'a str>,
    access_version: Option<&'a str>,
}

/// Return a fresh cache hit only when its bytes, version, and every pin match
/// the origin metadata read and the parent's access-stage identity. Otherwise
/// the normal conditional/download path runs.
async fn verified_fresh_http_entry(
    context: HttpDataContext<'_>,
) -> Result<Option<(PathBuf, CachedFile)>, RemoteError> {
    let HttpDataContext {
        cache,
        display,
        key,
        name,
        cached,
        manifest,
        authority_validator: authority_version,
        required_sha256,
        expected_version,
        expected_sha256,
        ..
    } = context;
    let Some(entry) = cached else {
        return Ok(None);
    };
    let Some(authority_version) = authority_version else {
        // A parent digest alone cannot prove that an unversioned origin has not
        // changed. Require a real validator or pay for the origin comparison.
        return Ok(None);
    };
    let cached_version = entry.data.validator.as_deref().unwrap_or("unversioned");
    if verify_http_version_pin(display, expected_version, cached_version).is_err() {
        // A stale execution cache is a miss. The parent pin was already checked
        // against origin access metadata, and fetch_data verifies the new body.
        return Ok(None);
    }
    if verify_http_access_version(display, authority_version, cached_version).is_err() {
        // A changed origin is refreshed, not rejected. An access-stage pin was
        // already enforced above and fetch_data will re-check it on the new body.
        return Ok(None);
    }
    let path = data_path(cache, key, name, &entry.data.sha256);
    if !verify_cached_file(cache, &path, &entry.data, display).await
        || !digest_satisfies(manifest, &entry.data.sha256)
        || required_sha256.is_some_and(|required| required != entry.data.sha256)
    {
        return Ok(None);
    }
    if verify_expected_content_pin(display, expected_sha256, &entry.data.sha256).is_err() {
        return Ok(None);
    }
    Ok(Some((path, entry.data.clone())))
}

fn is_revalidatable_http_validator(validator: &str) -> bool {
    if validator.starts_with("etag:") {
        return true;
    }
    validator
        .strip_prefix("lm:")
        .and_then(|rest| rest.rsplit_once('|').map(|(_, length)| length))
        .is_some_and(|length| !length.is_empty())
}

/// Fetch the data object, revalidating a cached entry when it carries a
/// validator.
///
/// A `304 Not Modified` serves the cached file only after its bytes are proven
/// to match the recorded digest and the manifest's declared digest. Anything
/// the cache cannot vouch for — a missing or corrupted file, a manifest that now
/// declares a different digest — falls back to an unconditional download rather
/// than serving unverified bytes.
async fn fetch_data(context: HttpDataContext<'_>) -> Result<(PathBuf, CachedFile), RemoteError> {
    let HttpDataContext {
        cache,
        location,
        display,
        fetcher,
        key,
        name,
        cached,
        manifest,
        required_sha256,
        expected_version,
        expected_sha256,
        access_version: authority_version,
        ..
    } = context;
    let validator = cached
        .and_then(|entry| entry.data.validator.as_deref())
        .filter(|validator| is_revalidatable_http_validator(validator))
        // A 304 would inherit that real cached validator and contradict the
        // parent's unversioned data identity. Fetch the body unconditionally.
        .filter(|_| expected_version != Some("unversioned"));
    let outcome = fetcher
        .fetch_conditional(location, None, validator, None)
        .await
        .map_err(|error| http_error_at(display, error, RemoteStage::Materialize))?;
    let actual_version = outcome
        .version
        .as_deref()
        .or(validator)
        .unwrap_or("unversioned");
    // An unversioned parent means the data response had no real validator;
    // access-only Last-Modified evidence does not contradict that identity.
    // This arm sent no conditional validator, so it cannot inherit one on 304.
    let parent_version = if expected_version == Some("unversioned") {
        outcome.validator.as_deref().unwrap_or("unversioned")
    } else {
        actual_version
    };
    verify_http_version_pin(display, expected_version, parent_version)?;
    if let Some(authority_version) = authority_version {
        verify_http_access_version(display, authority_version, actual_version)?;
    }
    if let Some(bytes) = outcome.bytes {
        let file = CachedFile::for_bytes(&bytes, outcome.validator);
        // Verify before storing: a download that contradicts the publisher's
        // manifest must not become a cache entry a later run could serve.
        verify_declared_digest(display, manifest, &file.sha256, false)?;
        verify_content_pin(display, required_sha256, &file.sha256)?;
        verify_expected_content_pin(display, expected_sha256, &file.sha256)?;
        let path = store(cache, key, name, &file.sha256, &bytes).await?;
        return Ok((path, file));
    }
    // `304 Not Modified`: the cached copy stands, but only if it still verifies.
    if let Some(entry) = cached {
        let path = data_path(cache, key, name, &entry.data.sha256);
        if verify_cached_file(cache, &path, &entry.data, display).await
            && digest_satisfies(manifest, &entry.data.sha256)
            && required_sha256.is_none_or(|required| required == entry.data.sha256)
            && expected_sha256.is_none_or(|expected| expected == entry.data.sha256)
        {
            return Ok((path, entry.data.clone()));
        }
    }
    // The cached copy is unusable (or absent); fetch it unconditionally.
    let outcome = fetcher
        .fetch_conditional(location, None, None, None)
        .await
        .map_err(|error| http_error_at(display, error, RemoteStage::Materialize))?;
    let actual_version = outcome.version.as_deref().unwrap_or("unversioned");
    let parent_version = if expected_version == Some("unversioned") {
        outcome.validator.as_deref().unwrap_or("unversioned")
    } else {
        actual_version
    };
    verify_http_version_pin(display, expected_version, parent_version)?;
    if let Some(authority_version) = authority_version {
        verify_http_access_version(display, authority_version, actual_version)?;
    }
    let bytes = outcome
        .bytes
        .ok_or_else(|| unexpected_not_modified(display))?;
    let file = CachedFile::for_bytes(&bytes, outcome.validator);
    verify_declared_digest(display, manifest, &file.sha256, false)?;
    verify_content_pin(display, required_sha256, &file.sha256)?;
    verify_expected_content_pin(display, expected_sha256, &file.sha256)?;
    let path = store(cache, key, name, &file.sha256, &bytes).await?;
    Ok((path, file))
}

/// A parsed sidecar and any bytes awaiting format validation before persistence.
#[derive(Default)]
struct Sidecar {
    manifest: Option<Manifest>,
    file: Option<CachedFile>,
    pending_bytes: Option<Vec<u8>>,
}

/// Map an over-limit manifest response to its stable access error.
fn manifest_transport_limit_error(display: &str) -> RemoteError {
    RemoteError::new(
        display,
        RemoteErrorKind::ManifestInvalid,
        RemoteStage::Access,
        "its manifest exceeds the 1 MiB transport bound",
        "A manifest is a small JSON document; check the published file",
    )
}

/// A single-file reference may carry a `<file>.aiperf.json` sidecar. A URL with
/// any non-signing query parameters is a different object identity, so its
/// sidecar is not probed. Signing-envelope parameters and fragments are
/// stripped for the lookup, while userinfo remains available for same-origin
/// Basic authentication.
///
/// `reference` and `display` are borrowed from the caller: the reference is the
/// parsed authored URL and the display is its redacted spelling, both already
/// computed for the resolve. A cached sidecar carrying a validator is
/// revalidated; a `304` serves the cached manifest after its digest verifies.
async fn sidecar_manifest(
    cache: &CacheContext,
    reference: &RemoteRef,
    display: &str,
    fetcher: &dyn DatasetFetcher,
    key: &str,
    cached: Option<&CachedFile>,
) -> Result<Sidecar, RemoteError> {
    let Some(location) = reference.sidecar_location() else {
        return Ok(Sidecar::default());
    };
    let sidecar_url = format!("{location}{SIDECAR_SUFFIX}");
    let validator = cached
        .and_then(|file| file.validator.as_deref())
        .filter(|validator| is_revalidatable_http_validator(validator));
    let outcome = match fetcher
        .fetch_conditional(
            &sidecar_url,
            None,
            validator,
            Some(crate::dataset::remote::manifest::MAX_MANIFEST_BYTES as u64),
        )
        .await
    {
        Ok(outcome) => outcome,
        Err(crate::dataset::error::DatasetError::ResponseBodyLimit(_)) => {
            return Err(manifest_transport_limit_error(display));
        }
        // A missing sidecar is the normal case; a server that answers 401/403
        // for a missing object (a public bucket does) is the same answer. An
        // unsigned probe derived only by stripping a signing envelope has no
        // independent authority, so any 4xx except 429 means no sidecar.
        Err(error) if is_absent_sidecar(&error) => return Ok(Sidecar::default()),
        Err(error) => return Err(http_error(display, error)),
    };
    let (bytes, validator, persist) = match outcome.bytes {
        Some(bytes) => (bytes.to_vec(), outcome.validator, true),
        None => match cached {
            Some(file) => {
                match read_verified_cached_file(
                    cache,
                    &sidecar_path(cache, key, &file.sha256),
                    file,
                    display,
                )
                .await
                {
                    // A 304 serves the cached sidecar; it is already on disk.
                    Some(bytes) => (bytes, file.validator.clone(), false),
                    // The cached sidecar is unusable; fetch it unconditionally.
                    None => {
                        return refetch_sidecar(fetcher, &sidecar_url, display).await;
                    }
                }
            }
            None => {
                return refetch_sidecar(fetcher, &sidecar_url, display).await;
            }
        },
    };
    finish_sidecar(bytes, validator, display, persist)
}

/// Fetch a sidecar unconditionally, after a `304` could not be served from the
/// cache. A sidecar that has since disappeared is still "no manifest".
async fn refetch_sidecar(
    fetcher: &dyn DatasetFetcher,
    sidecar_url: &str,
    display: &str,
) -> Result<Sidecar, RemoteError> {
    let outcome = match fetcher
        .fetch_conditional(
            sidecar_url,
            None,
            None,
            Some(crate::dataset::remote::manifest::MAX_MANIFEST_BYTES as u64),
        )
        .await
    {
        Ok(outcome) => outcome,
        Err(crate::dataset::error::DatasetError::ResponseBodyLimit(_)) => {
            return Err(manifest_transport_limit_error(display));
        }
        Err(error) if is_absent_sidecar(&error) => return Ok(Sidecar::default()),
        Err(error) => return Err(http_error(display, error)),
    };
    let bytes = outcome
        .bytes
        .ok_or_else(|| unexpected_not_modified(display))?;
    finish_sidecar(bytes.to_vec(), outcome.validator, display, true)
}

/// Parse a fetched sidecar body, or report that there is no manifest.
///
/// Retain freshly fetched bytes for the caller to persist only after the
/// authored format agrees; a validated `304` needs no write.
fn finish_sidecar(
    bytes: Vec<u8>,
    validator: Option<String>,
    display: &str,
    persist: bool,
) -> Result<Sidecar, RemoteError> {
    // SPA catch-alls and SSO landing pages answer any path with a 200 HTML
    // page. The oracle skips a sidecar whose Content-Type is HTML
    // (`http.py` `_sidecar`); match the same intent by content — a JSON
    // manifest never starts with `<`.
    if looks_like_html(&bytes) {
        return Ok(Sidecar::default());
    }
    let manifest = Manifest::parse(&bytes, ManifestKind::Sidecar, display)?;
    let file = CachedFile::for_bytes(&bytes, validator);
    Ok(Sidecar {
        manifest: Some(manifest),
        file: Some(file),
        pending_bytes: persist.then_some(bytes),
    })
}

/// Whether an error means "this origin has no sidecar", not "the fetch failed".
/// Any 4xx except 429 is an absent optional manifest; throttling and server
/// errors remain transient failures instead of discarding a valid manifest.
fn is_absent_sidecar(error: &crate::dataset::error::DatasetError) -> bool {
    match error {
        crate::dataset::error::DatasetError::HttpStatus { status, .. } => {
            (400..=499).contains(status) && *status != 429
        }
        _ => false,
    }
}

/// Whether a fetched sidecar body is an HTML page rather than a manifest.
fn looks_like_html(bytes: &[u8]) -> bool {
    matches!(
        bytes
            .iter()
            .copied()
            .find(|byte| !byte.is_ascii_whitespace()),
        Some(b'<')
    )
}

/// Whether a cached digest satisfies the manifest's declared digest.
fn digest_satisfies(manifest: Option<&Manifest>, actual: &str) -> bool {
    match manifest.and_then(|manifest| manifest.sha256.as_deref()) {
        Some(declared) => declared == actual,
        None => true,
    }
}

/// Enforce a host-pinned content identity before caching or returning bytes.
fn verify_content_pin(
    display: &str,
    required_sha256: Option<&str>,
    actual: &str,
) -> Result<(), RemoteError> {
    let Some(required) = required_sha256 else {
        return Ok(());
    };
    if required == actual {
        return Ok(());
    }
    Err(RemoteError::new(
        display,
        RemoteErrorKind::ChecksumMismatch,
        RemoteStage::Materialize,
        format!(
            "the downloaded file's sha256 is {actual}, but the reference pins sha256 {required}"
        ),
        "Resolve the unpinned reference again to accept changed content",
    ))
}

/// Render the canonical public pin without duplicating an authored fragment.
fn pinned_http_ref(display: &str, actual: &str) -> String {
    let base = display
        .split_once("#sha256=")
        .map_or(display, |(base, _)| base);
    format!("{base}#sha256={actual}")
}

/// The error for an origin that answers an unconditional request with `304`.
fn unexpected_not_modified(display: &str) -> RemoteError {
    RemoteError::new(
        display,
        RemoteErrorKind::Transient,
        RemoteStage::Access,
        "the server answered an unconditional request with 304 Not Modified",
        "Retry",
    )
}

async fn resolve_s3(
    cache: &CacheContext,
    reference: &RemoteRef,
    authored_format: Option<&str>,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    let transport = crate::dataset::remote::s3::AwsS3Transport::from_environment()
        .await
        .map_err(|error| s3_error(&reference.display(), error, RemoteStage::Access))?;
    resolve_s3_with_transport_and_constraints(
        cache,
        reference,
        authored_format,
        &transport,
        constraints,
    )
    .await
}

#[cfg(test)]
async fn resolve_s3_with_transport(
    reference: &RemoteRef,
    authored_format: Option<&str>,
    transport: &dyn crate::dataset::remote::s3::S3Transport,
) -> Result<ResolvedInput, RemoteError> {
    resolve_s3_with_transport_and_constraints(
        &CacheContext::new(None),
        reference,
        authored_format,
        transport,
        ResolveConstraints::default(),
    )
    .await
}

async fn resolve_s3_with_transport_and_constraints(
    cache: &CacheContext,
    reference: &RemoteRef,
    authored_format: Option<&str>,
    transport: &dyn crate::dataset::remote::s3::S3Transport,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    let parsed = reference.parsed();
    let display = reference.display();
    if parsed.is_container && parsed.revision.is_some() {
        return Err(RemoteError::new(
            &display,
            RemoteErrorKind::NotFound,
            RemoteStage::Access,
            "an S3 prefix cannot carry ?versionId=",
            "Point at one object version or drop the versionId",
        ));
    }
    let key = parsed.path.as_deref().unwrap_or("");
    if !parsed.is_container {
        match transport
            .head(&parsed.location, key, parsed.revision.as_deref())
            .await
        {
            Ok(head) => {
                return resolve_s3_object(
                    cache,
                    reference,
                    key,
                    S3ObjectSource {
                        head,
                        root_manifest: None,
                    },
                    authored_format,
                    transport,
                    true,
                    constraints,
                )
                .await;
            }
            Err(error)
                if error.absence == crate::dataset::remote::s3::S3Absence::MissingObject
                    && parsed.revision.is_none() =>
            {
                // Only confirmed object absence may probe a prefix.
            }
            Err(error)
                if matches!(
                    error.absence,
                    crate::dataset::remote::s3::S3Absence::MissingObject
                        | crate::dataset::remote::s3::S3Absence::MissingVersion
                ) && parsed.revision.is_some() =>
            {
                return Err(RemoteError::new(
                    &display,
                    RemoteErrorKind::RevisionNotFound,
                    RemoteStage::Access,
                    "the requested S3 object version does not exist",
                    "Check the versionId or resolve the latest object again",
                ));
            }
            Err(error) => return Err(s3_error(&display, error, RemoteStage::Access)),
        }
    }
    resolve_s3_prefix(
        cache,
        reference,
        key,
        authored_format,
        transport,
        constraints,
    )
    .await
}

struct S3ObjectSource {
    head: crate::dataset::remote::s3::S3ObjectMetadata,
    root_manifest: Option<(Manifest, Bytes)>,
}

#[allow(clippy::too_many_arguments)]
async fn resolve_s3_object(
    cache: &CacheContext,
    reference: &RemoteRef,
    key: &str,
    source: S3ObjectSource,
    authored_format: Option<&str>,
    transport: &dyn crate::dataset::remote::s3::S3Transport,
    acquire_resolution_lock: bool,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    let S3ObjectSource {
        head,
        root_manifest,
    } = source;
    let display = reference.display();
    let parsed = reference.parsed();
    let version_id = head.version_id.clone().or_else(|| parsed.revision.clone());
    let pin = version_id
        .as_ref()
        .map(|version| format!("v:{version}"))
        .or_else(|| head.etag.as_ref().map(|etag| format!("etag:{etag}")))
        .unwrap_or_else(|| "unversioned".to_owned());
    verify_version_pin(&display, parsed.list_pin.as_deref(), &pin)?;
    let has_root_manifest = root_manifest.is_some();
    let (manifest, manifest_bytes) = match root_manifest {
        Some(manifest) => (Some(manifest.0), Some(manifest.1)),
        None => {
            let sidecar_key = format!("{key}{SIDECAR_SUFFIX}");
            match transport
                .get(&parsed.location, &sidecar_key, None, None, None)
                .await
            {
                Ok(object) => {
                    let manifest = Manifest::parse(&object.bytes, ManifestKind::Sidecar, &display)?;
                    (Some(manifest), Some(object.bytes))
                }
                Err(error)
                    if error.absence == crate::dataset::remote::s3::S3Absence::MissingObject =>
                {
                    (None, None)
                }
                Err(error) if error.kind == RemoteErrorKind::AuthDenied => {
                    // Readers without s3:ListBucket can receive 403 for a
                    // nonexistent sidecar. Only this optional sidecar arm treats
                    // that answer as absent; root/data 403 remains fatal.
                    (None, None)
                }
                Err(error) => return Err(s3_error(&display, error, RemoteStage::Access)),
            }
        }
    };
    let format = reconcile_format(&display, authored_format, manifest.as_ref())?;
    enforce_remote_graph_execution(&display, format.as_deref(), &constraints)?;
    let _download_lock = if acquire_resolution_lock {
        Some(acquire_download_lock(cache, &reference.canonical()).await?)
    } else {
        None
    };
    check_constraints(&display, manifest.as_ref(), constraints)?;
    verify_version_pin(&display, constraints.expected_version, &pin)?;
    let if_match = version_id
        .is_none()
        .then_some(head.etag.as_deref())
        .flatten();
    let canonical = reference.canonical();
    let cache_key = format!("{canonical}@{pin}");
    // Read a versioned entry once under the outer resolution lock. Unversioned
    // objects deliberately continue to the origin because the same label does
    // not establish byte identity.
    if pin != "unversioned"
        && let Some(cached) = read_s3_cache_entry(cache, &cache_key, &canonical).await?
        && let Some(resolved) = materialize_cached_s3_object(
            cache,
            reference,
            key,
            &cache_key,
            cached,
            manifest.clone(),
            manifest_bytes.clone(),
            format.clone(),
            has_root_manifest,
            constraints.sniff_first_record_timestamp,
            constraints.expected_sha256,
        )
        .await?
    {
        return Ok(resolved);
    }
    let prefix_first_record_has_timestamp = if constraints.sniff_first_record_timestamp {
        sniff_first_record_with(key, |nbytes| {
            let display = display.clone();
            let version_id = version_id.clone();
            Box::pin(async move {
                let object = transport
                    .get(
                        &parsed.location,
                        key,
                        version_id.as_deref(),
                        if_match,
                        Some((0, nbytes)),
                    )
                    .await
                    .map_err(|error| s3_error(&display, error, RemoteStage::Access))?;
                let complete = (object.bytes.len() as u64) < nbytes;
                Ok((object.bytes.to_vec(), complete, None))
            })
        })
        .await?
        .0
    } else {
        None
    };
    let object = transport
        .get(&parsed.location, key, version_id.as_deref(), if_match, None)
        .await
        .map_err(|error| {
            if error.kind == RemoteErrorKind::ChecksumMismatch {
                RemoteError::new(
                    &display,
                    RemoteErrorKind::NotFound,
                    RemoteStage::Materialize,
                    "the S3 object changed after its version was pinned",
                    "Run again to pin the new version",
                )
            } else {
                s3_error(&display, error, RemoteStage::Materialize)
            }
        })?;
    let sha256 = hex_digest(&object.bytes);
    verify_declared_digest(&display, manifest.as_ref(), &sha256, false)?;
    verify_expected_content_pin(&display, constraints.expected_sha256, &sha256)?;
    let local_path = store(
        cache,
        &cache_key,
        file_repo_name(key),
        &sha256,
        object.bytes.clone(),
    )
    .await?;
    let pinned_ref = s3_pinned_ref(reference, Some(&pin), Some(key));
    let entry = CacheEntry {
        canonical: Some(reference.canonical()),
        object_key: Some(key.to_owned()),
        data: CachedFile {
            sha256: sha256.clone(),
            size_bytes: object.bytes.len() as u64,
            validator: None,
        },
        sidecar: manifest_bytes.as_ref().map(|bytes| CachedFile {
            sha256: hex_digest(bytes),
            size_bytes: bytes.len() as u64,
            validator: None,
        }),
        pinned_ref: Some(pinned_ref.clone()),
        resolved_version: Some(pin.clone()),
        format: format.clone(),
        root_manifest: has_root_manifest,
        directory: None,
    };
    if let Some(bytes) = manifest_bytes.as_ref() {
        write_atomically(
            cache,
            &sidecar_path(cache, &cache_key, &hex_digest(bytes)),
            bytes,
        )
        .await?;
    }
    write_cache_entry(cache, &cache_key, &entry).await?;
    if reference.parsed().revision.is_none() && reference.parsed().list_pin.is_none() {
        write_latest_s3_version(cache, &reference.canonical(), &cache_key).await?;
    }
    Ok(ResolvedInput {
        local_path,
        format,
        pinned_ref,
        manifest,
        sha256: sha256.clone(),
        data_is_dir: false,
        layout: None,
        resolved_version: pin,
        files: vec![ResolvedFile {
            path: file_repo_name(key).to_owned(),
            sha256,
            size_bytes: object.bytes.len() as u64,
        }],
        manifest_sha256: entry.sidecar.as_ref().map(|file| file.sha256.clone()),
        prefix_first_record_has_timestamp,
    })
}

/// Serve a versioned S3 object from its verified cache entry, updating a
/// changed same-version sidecar without downloading the data object again.
#[allow(clippy::too_many_arguments)]
async fn materialize_cached_s3_object(
    cache: &CacheContext,
    reference: &RemoteRef,
    key: &str,
    cache_key: &str,
    mut cached: CacheEntry,
    manifest: Option<Manifest>,
    manifest_bytes: Option<Bytes>,
    format: Option<String>,
    has_root_manifest: bool,
    sniff_first_record_timestamp: bool,
    expected_sha256: Option<&str>,
) -> Result<Option<ResolvedInput>, RemoteError> {
    if cached.directory.is_some() || cached.object_key.as_deref() != Some(key) {
        return Ok(None);
    }
    let display = reference.display();
    let name = file_repo_name(key);
    let local_path = data_path(cache, cache_key, name, &cached.data.sha256);
    if !verify_cached_file(cache, &local_path, &cached.data, &display).await {
        return Ok(None);
    }
    if !digest_satisfies(manifest.as_ref(), &cached.data.sha256) {
        return Ok(None);
    }
    verify_expected_content_pin(&display, expected_sha256, &cached.data.sha256)?;
    let prefix_first_record_has_timestamp = if sniff_first_record_timestamp {
        sniff_first_record_with(key, |nbytes| {
            let display = display.clone();
            let path = local_path.clone();
            let expected = cached.data.clone();
            Box::pin(async move {
                let bytes = read_cached_prefix(cache, &path, &expected, nbytes)
                    .await
                    .ok_or_else(|| {
                        RemoteError::new(
                            &display,
                            RemoteErrorKind::Transient,
                            RemoteStage::Access,
                            "the cached S3 object disappeared during its prefix read",
                            "Retry",
                        )
                    })?;
                let complete = expected.size_bytes <= nbytes;
                Ok((bytes, complete, None))
            })
        })
        .await?
        .0
    } else {
        None
    };
    cached.sidecar = manifest_bytes
        .as_ref()
        .map(|bytes| CachedFile::for_bytes(bytes, None));
    cached.format = format.clone();
    cached.root_manifest = has_root_manifest;
    let original = read_s3_cache_entry(cache, cache_key, &reference.canonical()).await?;
    if original.as_ref() != Some(&cached) {
        if let Some(bytes) = manifest_bytes.as_ref() {
            write_atomically(
                cache,
                &sidecar_path(cache, cache_key, &hex_digest(bytes)),
                bytes,
            )
            .await?;
        }
        write_cache_entry(cache, cache_key, &cached).await?;
    }
    if reference.parsed().revision.is_none() && reference.parsed().list_pin.is_none() {
        write_latest_s3_version(cache, &reference.canonical(), cache_key).await?;
    }
    let manifest_sha256 = cached.sidecar.as_ref().map(|file| file.sha256.clone());
    let sha256 = cached.data.sha256.clone();
    let pinned_ref = s3_pinned_ref(
        reference,
        cached.resolved_version.as_deref(),
        cached.object_key.as_deref(),
    );
    let resolved_version = cached
        .resolved_version
        .clone()
        .unwrap_or_else(|| "unversioned".to_owned());
    Ok(Some(ResolvedInput {
        local_path,
        format,
        pinned_ref,
        manifest,
        sha256: sha256.clone(),
        data_is_dir: false,
        layout: None,
        resolved_version,
        files: vec![ResolvedFile {
            path: name.to_owned(),
            sha256,
            size_bytes: cached.data.size_bytes,
        }],
        manifest_sha256,
        prefix_first_record_has_timestamp,
    }))
}

struct S3DirectoryManifest {
    manifest: Manifest,
    bytes: Bytes,
    format: Option<String>,
}

/// Serve a versioned S3 manifest directory without relisting or downloading
/// its objects. Every path and digest is rederived from the pinned cache key.
async fn materialize_cached_s3_directory(
    cache: &CacheContext,
    reference: &RemoteRef,
    cache_key: &str,
    mut cached: CacheEntry,
    target: &str,
    source: S3DirectoryManifest,
) -> Result<Option<ResolvedInput>, RemoteError> {
    let S3DirectoryManifest {
        manifest,
        bytes: manifest_bytes,
        format,
    } = source;
    let display = reference.display();
    let Some(directory) = cached.directory.clone() else {
        return Ok(None);
    };
    if directory.target != target || !is_safe_repo_path(target) {
        return Ok(None);
    }
    for file in &directory.files {
        if !is_safe_repo_path(&file.path) {
            return Ok(None);
        }
        let path = data_path(cache, cache_key, &file.path, &file.file.sha256);
        if !verify_cached_file(cache, &path, &file.file, &display).await {
            return Ok(None);
        }
    }
    let first = &directory.files[0];
    let root = snapshot_root(
        &data_path(cache, cache_key, &first.path, &first.file.sha256),
        &first.path,
        &display,
    )?;
    let local_path = root.join(target);
    verify_declared_digest(&display, Some(&manifest), "", true)?;
    cached.sidecar = Some(CachedFile::for_bytes(&manifest_bytes, None));
    cached.format = format.clone();
    cached.root_manifest = true;
    let original = read_s3_cache_entry(cache, cache_key, &reference.canonical()).await?;
    if original.as_ref() != Some(&cached) {
        write_atomically(
            cache,
            &sidecar_path(cache, cache_key, &hex_digest(&manifest_bytes)),
            &manifest_bytes,
        )
        .await?;
        write_cache_entry(cache, cache_key, &cached).await?;
    }
    if reference.parsed().revision.is_none() && reference.parsed().list_pin.is_none() {
        write_latest_s3_version(cache, &reference.canonical(), cache_key).await?;
    }
    let manifest_sha256 = cached.sidecar.as_ref().map(|file| file.sha256.clone());
    let pinned_ref = s3_pinned_ref(
        reference,
        cached.resolved_version.as_deref(),
        cached.object_key.as_deref(),
    );
    let resolved_version = cached
        .resolved_version
        .clone()
        .unwrap_or_else(|| "unversioned".to_owned());
    let files = directory
        .files
        .iter()
        .map(|file| ResolvedFile {
            path: file.path.clone(),
            sha256: file.file.sha256.clone(),
            size_bytes: file.file.size_bytes,
        })
        .collect();
    Ok(Some(ResolvedInput {
        local_path,
        format,
        pinned_ref,
        manifest: Some(manifest),
        sha256: String::new(),
        data_is_dir: true,
        layout: None,
        resolved_version,
        files,
        manifest_sha256,
        prefix_first_record_has_timestamp: None,
    }))
}

/// Read at most `nbytes` through one retained no-follow cache descriptor.
async fn read_cached_prefix(
    cache: &CacheContext,
    path: &Path,
    expected: &CachedFile,
    nbytes: u64,
) -> Option<Vec<u8>> {
    use std::io::Read;

    let cache = cache.clone();
    let path = path.to_owned();
    let expected = expected.clone();
    tokio::task::spawn_blocking(move || {
        let (directory, name) = open_cache_parent(&cache, &path, false).ok().flatten()?;
        let mut file =
            aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, &name).ok()?;
        if !cached_file_is_private(&file) {
            return None;
        }
        if file.metadata().ok()?.len() != expected.size_bytes {
            return None;
        }
        let mut bytes = Vec::new();
        file.by_ref().take(nbytes).read_to_end(&mut bytes).ok()?;
        Some(bytes)
    })
    .await
    .ok()
    .flatten()
}

async fn resolve_s3_prefix(
    cache: &CacheContext,
    reference: &RemoteRef,
    prefix: &str,
    authored_format: Option<&str>,
    transport: &dyn crate::dataset::remote::s3::S3Transport,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    let display = reference.display();
    let bucket = &reference.parsed().location;
    let manifest_key = join_repo_path(prefix, ROOT_MANIFEST_NAME);
    let manifest_object = transport
        .get(bucket, &manifest_key, None, None, None)
        .await
        .map_err(|error| {
            if error.absence == crate::dataset::remote::s3::S3Absence::MissingObject
                && reference.parsed().is_container
            {
                RemoteError::new(
                    &display,
                    RemoteErrorKind::ManifestInvalid,
                    RemoteStage::Access,
                    "an S3 prefix requires an aiperf.json manifest",
                    "Add aiperf.json or point at one object",
                )
            } else {
                s3_error(&display, error, RemoteStage::Access)
            }
        })?;
    let manifest = Manifest::parse(&manifest_object.bytes, ManifestKind::Root, &display)?;
    let format = reconcile_format(&display, authored_format, Some(&manifest))?;
    enforce_remote_graph_execution(&display, format.as_deref(), &constraints)?;
    let _download_lock = acquire_download_lock(cache, &reference.canonical()).await?;
    check_constraints(&display, Some(&manifest), constraints)?;
    let target = join_repo_path(prefix, manifest.path.as_deref().unwrap_or_default());
    match transport.head(bucket, &target, None).await {
        Ok(head) => {
            return resolve_s3_object(
                cache,
                reference,
                &target,
                S3ObjectSource {
                    head,
                    root_manifest: Some((manifest, manifest_object.bytes)),
                },
                authored_format,
                transport,
                false,
                constraints,
            )
            .await;
        }
        Err(error) if error.absence == crate::dataset::remote::s3::S3Absence::MissingObject => {}
        Err(error) => return Err(s3_error(&display, error, RemoteStage::Access)),
    }
    let listing = list_s3_objects(bucket, &target, transport, &display).await?;
    let first_version = s3_listing_version(&manifest_object.bytes, &listing);
    verify_version_pin(
        &display,
        reference.parsed().list_pin.as_deref(),
        &first_version,
    )?;
    verify_version_pin(&display, constraints.expected_version, &first_version)?;
    let canonical = reference.canonical();
    let cache_key = format!("{canonical}@{first_version}");
    if let Some(cached) = read_s3_cache_entry(cache, &cache_key, &canonical).await?
        && let Some(resolved) = materialize_cached_s3_directory(
            cache,
            reference,
            &cache_key,
            cached,
            &target,
            S3DirectoryManifest {
                manifest: manifest.clone(),
                bytes: manifest_object.bytes.clone(),
                format: format.clone(),
            },
        )
        .await?
    {
        return Ok(resolved);
    }
    // Only a cache miss pays for the second listing and full object downloads.
    let relisted = list_s3_objects(bucket, &target, transport, &display).await?;
    let second_version = s3_listing_version(&manifest_object.bytes, &relisted);
    if first_version != second_version {
        return Err(RemoteError::new(
            &display,
            RemoteErrorKind::NotFound,
            RemoteStage::Materialize,
            "the S3 prefix listing changed after it was pinned",
            "Run again to pin the new listing",
        ));
    }
    if relisted.is_empty() {
        return Err(RemoteError::new(
            &display,
            RemoteErrorKind::ManifestInvalid,
            RemoteStage::Access,
            format!("the S3 prefix {target} has no data objects"),
            "Point at an object or a non-empty manifest folder",
        ));
    }
    let mut local_files = Vec::with_capacity(relisted.len());
    let mut cached_files = Vec::with_capacity(relisted.len());
    for object in &relisted {
        let etag = object.etag.as_deref().ok_or_else(|| {
            RemoteError::new(
                &display,
                RemoteErrorKind::ManifestInvalid,
                RemoteStage::Access,
                format!("the S3 listing for {} has no ETag", object.key),
                "Use a bucket whose listings pin object generations",
            )
        })?;
        let downloaded = transport
            .get(bucket, &object.key, None, Some(etag), None)
            .await
            .map_err(|error| {
                if error.kind == RemoteErrorKind::ChecksumMismatch {
                    RemoteError::new(
                        &display,
                        RemoteErrorKind::NotFound,
                        RemoteStage::Materialize,
                        "an S3 prefix object changed after its version was pinned",
                        "Run again to pin the new listing",
                    )
                } else {
                    s3_error(&display, error, RemoteStage::Materialize)
                }
            })?;
        let digest = hex_digest(&downloaded.bytes);
        let local = store(cache, &cache_key, &object.key, &digest, &downloaded.bytes).await?;
        cached_files.push(CachedRepoFile {
            path: object.key.clone(),
            file: CachedFile {
                sha256: digest,
                size_bytes: downloaded.bytes.len() as u64,
                validator: None,
            },
        });
        local_files.push((local, object.key.clone()));
    }
    let first_root = snapshot_root(&local_files[0].0, &local_files[0].1, &display)?;
    let local_path = first_root.join(&target);
    verify_declared_digest(&display, Some(&manifest), "", true)?;
    let pinned_ref = format!(
        "s3://{}/{}#{}",
        bucket,
        prefix,
        crate::dataset::remote::refs::percent_encode(&first_version)
    );
    let entry = CacheEntry {
        canonical: Some(reference.canonical()),
        object_key: None,
        data: cached_files[0].file.clone(),
        sidecar: Some(CachedFile {
            sha256: hex_digest(&manifest_object.bytes),
            size_bytes: manifest_object.bytes.len() as u64,
            validator: None,
        }),
        pinned_ref: Some(pinned_ref.clone()),
        resolved_version: Some(first_version.clone()),
        format: format.clone(),
        root_manifest: true,
        directory: Some(CachedDirectory {
            target: target.clone(),
            files: cached_files.clone(),
        }),
    };
    write_atomically(
        cache,
        &sidecar_path(cache, &cache_key, &hex_digest(&manifest_object.bytes)),
        &manifest_object.bytes,
    )
    .await?;
    write_cache_entry(cache, &cache_key, &entry).await?;
    if reference.parsed().revision.is_none() && reference.parsed().list_pin.is_none() {
        write_latest_s3_version(cache, &reference.canonical(), &cache_key).await?;
    }
    Ok(ResolvedInput {
        local_path,
        format,
        pinned_ref,
        manifest: Some(manifest),
        sha256: String::new(),
        data_is_dir: true,
        layout: None,
        resolved_version: first_version,
        files: cached_files
            .iter()
            .map(|file| ResolvedFile {
                path: file.path.clone(),
                sha256: file.file.sha256.clone(),
                size_bytes: file.file.size_bytes,
            })
            .collect(),
        manifest_sha256: entry.sidecar.as_ref().map(|file| file.sha256.clone()),
        prefix_first_record_has_timestamp: None,
    })
}

async fn list_s3_objects(
    bucket: &str,
    prefix: &str,
    transport: &dyn crate::dataset::remote::s3::S3Transport,
    display: &str,
) -> Result<Vec<crate::dataset::remote::s3::S3ListedObject>, RemoteError> {
    let prefix = format!("{}/", prefix.trim_end_matches('/'));
    let mut objects = Vec::new();
    let mut continuation = None;
    loop {
        let page = transport
            .list(bucket, &prefix, continuation.as_deref())
            .await
            .map_err(|error| s3_error(display, error, RemoteStage::Access))?;
        for object in page.objects {
            if object.key.ends_with('/') {
                continue;
            }
            if object
                .key
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
            {
                return Err(RemoteError::new(
                    display,
                    RemoteErrorKind::ManifestInvalid,
                    RemoteStage::Access,
                    format!(
                        "the S3 listing contains an unsafe object key {:?}",
                        object.key
                    ),
                    "Remove folder markers and relative-path components from the dataset prefix",
                ));
            }
            objects.push(object);
        }
        let next = page.next_token;
        if next.is_none() || next == continuation {
            break;
        }
        continuation = next;
    }
    objects.sort_by(|left, right| left.key.cmp(&right.key));
    if objects.windows(2).any(|pair| pair[0].key == pair[1].key) {
        return Err(RemoteError::new(
            display,
            RemoteErrorKind::ManifestInvalid,
            RemoteStage::Access,
            "the S3 listing contains a duplicate object key",
            "Retry the listing or use a versioned manifest",
        ));
    }
    Ok(objects)
}

fn s3_listing_version(
    manifest: &[u8],
    objects: &[crate::dataset::remote::s3::S3ListedObject],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(manifest);
    for object in objects {
        hasher.update(object.key.as_bytes());
        hasher.update([0]);
        hasher.update(object.etag.as_deref().unwrap_or_default().as_bytes());
        hasher.update([0]);
    }
    format!("list:{}", &hex_encode(&hasher.finalize())[..32])
}

fn s3_error(
    display: &str,
    error: crate::dataset::remote::s3::S3Error,
    stage: RemoteStage,
) -> RemoteError {
    let crate::dataset::remote::s3::S3Error {
        kind,
        message,
        network,
        ..
    } = error;
    let hint = "Check the S3 reference, AWS credentials, region, and endpoint, then retry";
    if network {
        RemoteError::network(display, kind, stage, message, hint)
    } else {
        RemoteError::new(display, kind, stage, message, hint)
    }
}

fn is_commit_hash(revision: &str) -> bool {
    crate::dataset::remote::refs::is_immutable_hf_revision(revision)
}

async fn fetch_hf_revision_metadata(
    cache: &CacheContext,
    dataset: &str,
    revision: &str,
    fetcher: &dyn DatasetFetcher,
    token: Option<&str>,
    display: &str,
) -> Result<crate::dataset::huggingface::RevisionMetadata, RemoteError> {
    let metadata = crate::dataset::huggingface::dataset_revision_metadata(
        &cache.hf_endpoint,
        dataset,
        revision,
        fetcher,
        token,
    )
    .await
    .map_err(|error| hf_metadata_error(display, error))?;
    persist_hf_revision_metadata(cache, dataset, revision, &metadata).await?;
    Ok(metadata)
}

async fn persist_hf_revision_metadata(
    cache: &CacheContext,
    dataset: &str,
    revision: &str,
    metadata: &crate::dataset::huggingface::RevisionMetadata,
) -> Result<(), RemoteError> {
    let canonical = format!(
        "hf-meta-v1:{}:{dataset}:{revision}",
        cache.endpoint_component()
    );
    let cache_key = format!("{canonical}@{}", metadata.commit);
    let bytes = serde_json::to_vec(&serde_json::json!({
        "sha": metadata.commit,
        "siblings": metadata.files.iter().map(|file| {
            let mut sibling = serde_json::Map::new();
            sibling.insert("rfilename".to_owned(), file.path.clone().into());
            if let Some(size) = file.size {
                sibling.insert("size".to_owned(), size.into());
            }
            sibling
        }).collect::<Vec<_>>(),
    }))
    .map_err(|error| store_message(&metadata_path(cache, &canonical), error.to_string()))?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err(RemoteError::new(
            &canonical,
            RemoteErrorKind::ManifestInvalid,
            RemoteStage::Access,
            "the Hugging Face revision metadata exceeds 16 MiB",
            "Use a smaller repository inventory",
        ));
    }
    let entry = CacheEntry {
        canonical: Some(canonical.clone()),
        object_key: None,
        data: CachedFile::for_bytes(b"", None),
        sidecar: Some(CachedFile::for_bytes(&bytes, None)),
        pinned_ref: Some(canonical.clone()),
        resolved_version: Some(metadata.commit.clone()),
        format: None,
        root_manifest: false,
        directory: None,
    };
    write_atomically(
        cache,
        &sidecar_path(cache, &cache_key, &hex_digest(&bytes)),
        &bytes,
    )
    .await?;
    write_cache_entry(cache, &cache_key, &entry).await?;
    write_latest_s3_version(cache, &canonical, &cache_key).await
}

async fn probe_hf_revision_metadata(
    cache: &CacheContext,
    dataset: &str,
    revision: &str,
) -> Result<Option<crate::dataset::huggingface::RevisionMetadata>, RemoteError> {
    let canonical = format!(
        "hf-meta-v1:{}:{dataset}:{revision}",
        cache.endpoint_component()
    );
    let display = format!("hf://datasets/{dataset}@{revision}");
    let cache_key = if is_commit_hash(revision) {
        format!("{canonical}@{revision}")
    } else {
        let Some(key) = read_latest_s3_version(cache, &canonical).await? else {
            return Ok(None);
        };
        key
    };
    let Some(cached) = read_s3_cache_entry(cache, &cache_key, &canonical).await? else {
        return Ok(None);
    };
    let Some(sidecar) = cached.sidecar.as_ref() else {
        return Ok(None);
    };
    let Some(bytes) = read_verified_cached_file_with_limit(
        cache,
        &sidecar_path(cache, &cache_key, &sidecar.sha256),
        sidecar,
        &display,
        16 * 1024 * 1024,
    )
    .await
    else {
        return Ok(None);
    };
    let Ok(info) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return Ok(None);
    };
    let Ok(metadata) =
        crate::dataset::huggingface::revision_metadata_from_value(&info, dataset, revision)
    else {
        return Ok(None);
    };
    let expected = cache_key
        .strip_prefix(&format!("{canonical}@"))
        .unwrap_or_default();
    Ok((metadata.commit == expected).then_some(metadata))
}

async fn resolve_hugging_face(
    cache: &CacheContext,
    reference: &RemoteRef,
    authored_format: Option<&str>,
    fetcher: &dyn DatasetFetcher,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    resolve_hugging_face_with_mode(
        cache,
        reference,
        authored_format,
        fetcher,
        constraints,
        false,
    )
    .await
}

async fn resolve_hugging_face_offline(
    cache: &CacheContext,
    reference: &RemoteRef,
    authored_format: Option<&str>,
    fetcher: &dyn DatasetFetcher,
    constraints: ResolveConstraints<'_>,
) -> Result<ResolvedInput, RemoteError> {
    resolve_hugging_face_with_mode(
        cache,
        reference,
        authored_format,
        fetcher,
        constraints,
        true,
    )
    .await
}

async fn resolve_hugging_face_with_mode(
    cache: &CacheContext,
    reference: &RemoteRef,
    authored_format: Option<&str>,
    fetcher: &dyn DatasetFetcher,
    constraints: ResolveConstraints<'_>,
    offline: bool,
) -> Result<ResolvedInput, RemoteError> {
    let display = reference.display();
    let parsed = reference.parsed();
    let dataset = parsed.location.as_str();
    let revision = parsed.revision.as_deref().unwrap_or("main");
    let token = aiperf_core::hf_credentials::resolve_hf_token();
    // Validate every cached metadata entry before a moving-ref origin request.
    // Online moving refs discard this metadata and refresh it; immutable commits
    // can use it directly. Unsafe cache authority never becomes an origin call.
    let cached_metadata = probe_hf_revision_metadata(cache, dataset, revision).await?;
    let metadata = if offline {
        cached_metadata.ok_or_else(|| {
            offline_error(
                &display,
                "the Hugging Face revision metadata is missing or corrupt in the remote cache",
            )
        })?
    } else if is_commit_hash(revision)
        && let Some(metadata) = cached_metadata
    {
        metadata
    } else {
        fetch_hf_revision_metadata(
            cache,
            dataset,
            revision,
            fetcher,
            token.as_deref(),
            &display,
        )
        .await?
    };
    let commit = metadata.commit;
    let file_context = HfFileContext {
        cache,
        dataset,
        revision: &commit,
        fetcher,
        offline,
    };
    verify_version_pin(&display, constraints.expected_version, &commit)?;
    let inventory: std::collections::BTreeMap<String, Option<u64>> = metadata
        .files
        .into_iter()
        .map(|file| (file.path, file.size))
        .collect();
    if let Some(path) = inventory.keys().find(|path| !is_safe_hf_cache_path(path)) {
        return Err(unsafe_cache(
            Path::new(path),
            "the Hugging Face repository path is unsafe in the local cache",
        ));
    }

    let mut layout = None;
    let mut manifest_sha256 = None;
    let (manifest, data_path, data_is_dir, data_files) = if let Some(path) = &parsed.path
        && inventory.contains_key(path)
    {
        let sidecar = format!("{path}{SIDECAR_SUFFIX}");
        let manifest = read_hf_manifest(
            file_context,
            &sidecar,
            ManifestKind::Sidecar,
            &display,
            &inventory,
        )
        .await?;
        let manifest = manifest.map(|(manifest, sha256)| {
            manifest_sha256 = Some(sha256);
            manifest
        });
        (manifest, path.clone(), false, vec![path.clone()])
    } else {
        let base = parsed.path.as_deref().unwrap_or("");
        let manifest_path = join_repo_path(base, ROOT_MANIFEST_NAME);
        let manifest = read_hf_manifest(
            file_context,
            &manifest_path,
            ManifestKind::Root,
            &display,
            &inventory,
        )
        .await?;
        if let Some((manifest, sha256)) = manifest {
            manifest_sha256 = Some(sha256);
            let target = join_repo_path(base, manifest.path.as_deref().unwrap_or_default());
            if inventory.contains_key(&target) {
                (Some(manifest), target.clone(), false, vec![target])
            } else {
                let files = manifest_folder_files(&target, &inventory, &display)?;
                (Some(manifest), target, true, files)
            }
        } else {
            let (folder, files) = discover_parquet_layout(base, &inventory, &display)?;
            layout = Some("hf_parquet".to_owned());
            (None, folder, true, files)
        }
    };
    if data_files.is_empty() {
        return Err(RemoteError::new(
            &display,
            RemoteErrorKind::ManifestInvalid,
            RemoteStage::Access,
            format!("{dataset} has no data files at the selected path"),
            "Point at a data file, a manifest-named folder, or a Parquet split",
        ));
    }
    if data_is_dir {
        verify_hf_directory_aliases(&data_files, &display)?;
    }
    let format = reconcile_format(&display, authored_format, manifest.as_ref())?;
    enforce_remote_graph_execution(&display, format.as_deref(), &constraints)?;
    let _download_lock = acquire_download_lock(cache, &reference.canonical()).await?;
    check_constraints(&display, manifest.as_ref(), constraints)?;
    let prefix_first_record_has_timestamp =
        if offline || data_is_dir || !constraints.sniff_first_record_timestamp {
            None
        } else {
            let path = &data_files[0];
            let url = hf_file_url(&cache.hf_endpoint, dataset, &commit, path)
                .map_err(|error| hf_metadata_error(&display, error))?;
            sniff_first_record_with(path, |nbytes| {
                let display = display.clone();
                let url = url.clone();
                Box::pin(async move {
                    let outcome = fetcher
                        .fetch_prefix_once(
                            &url,
                            "",
                            aiperf_core::hf_credentials::resolve_hf_token().as_deref(),
                            nbytes,
                        )
                        .await
                        .map_err(|error| hf_metadata_error(&display, error))?;
                    let complete = outcome
                        .bytes
                        .as_ref()
                        .is_some_and(|bytes| (bytes.len() as u64) < nbytes);
                    Ok((
                        outcome.bytes.unwrap_or_default().to_vec(),
                        complete,
                        outcome.version,
                    ))
                })
            })
            .await?
            .0
        };
    let mut local_files = Vec::with_capacity(data_files.len());
    let mut resolved_files = Vec::with_capacity(data_files.len());
    for path in &data_files {
        let expected_size = inventory.get(path).copied().flatten();
        let local = download_hf_file_with_fetcher(
            file_context,
            path,
            expected_size,
            data_is_dir.then_some(data_path.as_str()),
            None,
        )
        .await?;
        let sha256 = file_sha256(&local, &display).await?;
        resolved_files.push(ResolvedFile {
            path: path.clone(),
            sha256,
            size_bytes: inventory.get(path).copied().flatten().unwrap_or_else(|| {
                std::fs::metadata(&local)
                    .map(|metadata| metadata.len())
                    .unwrap_or(0)
            }),
        });
        local_files.push(local);
    }
    let (local_path, sha256) = if data_is_dir {
        let mut root = snapshot_root(&local_files[0], &data_files[0], &display)?;
        for (local, path) in local_files.iter().zip(data_files.iter().skip(1)) {
            let other = snapshot_root(local, path, &display)?;
            if other != root {
                return Err(RemoteError::new(
                    &display,
                    RemoteErrorKind::UnsafePath,
                    RemoteStage::Materialize,
                    "the selected Hugging Face files do not share one snapshot root",
                    "Retry the pinned revision",
                ));
            }
        }
        if data_path != "." && !data_path.is_empty() {
            root = root.join(&data_path);
        }
        verify_declared_digest(&display, manifest.as_ref(), "", true)?;
        (root, String::new())
    } else {
        let local_path = local_files.remove(0);
        let sha256 = resolved_files[0].sha256.clone();
        verify_declared_digest(&display, manifest.as_ref(), &sha256, false)?;
        verify_expected_content_pin(&display, constraints.expected_sha256, &sha256)?;
        (local_path, sha256)
    };
    Ok(ResolvedInput {
        local_path,
        format,
        // Pin the authored reference at the immutable commit, not the
        // manifest-selected target: re-resolving it must reread the same
        // root or sidecar manifest and its compatibility constraints.
        pinned_ref: match parsed.path.as_deref() {
            Some(path) if !path.is_empty() => {
                format!("hf://datasets/{dataset}@{commit}/{path}")
            }
            _ => format!("hf://datasets/{dataset}@{commit}"),
        },
        manifest,
        sha256,
        data_is_dir,
        layout,
        resolved_version: commit.clone(),
        files: resolved_files,
        manifest_sha256,
        prefix_first_record_has_timestamp,
    })
}

#[derive(Clone, Copy)]
struct HfFileContext<'a> {
    cache: &'a CacheContext,
    dataset: &'a str,
    revision: &'a str,
    fetcher: &'a dyn DatasetFetcher,
    offline: bool,
}

/// Read a manifest known to the pinned inventory. Absence is a normal layout
/// signal, not a second unpinned download that could mix repository versions.
async fn read_hf_manifest(
    context: HfFileContext<'_>,
    path: &str,
    kind: ManifestKind,
    display: &str,
    inventory: &std::collections::BTreeMap<String, Option<u64>>,
) -> Result<Option<(Manifest, String)>, RemoteError> {
    if !inventory.contains_key(path) {
        return Ok(None);
    }
    let local = download_hf_file_with_fetcher(
        context,
        path,
        inventory.get(path).copied().flatten(),
        None,
        Some(crate::dataset::remote::manifest::MAX_MANIFEST_BYTES as u64),
    )
    .await?;
    let raw = read_bounded(&local, display).await?;
    let manifest_sha256 = hex_digest(&raw);
    Manifest::parse(&raw, kind, display).map(|manifest| Some((manifest, manifest_sha256)))
}

/// Only failures before a valid HTTP response may defer to a network-capable
/// pod. TLS/certificate, protocol, local-I/O, and HTTP-status failures remain
/// terminal instead of being hidden behind a generic code-less Download arm.
fn is_deferrable_download_error(error: &crate::dataset::error::DownloadError) -> bool {
    error.code.is_none()
        && matches!(
            error.error_type.as_str(),
            "TimeoutError"
                | "ConnectError"
                | "ClientConnectorError"
                | "ClientConnectorDNSError"
                | "ClientProxyConnectionError"
                | "UnixClientConnectorError"
                | "ServerDisconnectedError"
                | "ClientOSError"
                | "ConnectionReset"
        )
}

fn hf_metadata_error(display: &str, error: crate::dataset::error::DatasetError) -> RemoteError {
    let network = matches!(
        &error,
        crate::dataset::error::DatasetError::Download(error)
            if is_deferrable_download_error(error)
    );
    let (kind, what) = match error {
        crate::dataset::error::DatasetError::HttpStatus {
            status,
            message,
            error_code,
            ..
        } => {
            let kind = match error_code.as_deref() {
                Some("RevisionNotFound") => RemoteErrorKind::RevisionNotFound,
                Some("GatedRepo") => RemoteErrorKind::Gated,
                _ => match status {
                    401 if aiperf_core::hf_credentials::resolve_hf_token().is_some() => {
                        RemoteErrorKind::AuthDenied
                    }
                    401 => RemoteErrorKind::AuthMissing,
                    403 => RemoteErrorKind::AuthDenied,
                    404 | 410 => RemoteErrorKind::NotFound,
                    429 | 500..=599 => RemoteErrorKind::Transient,
                    _ => RemoteErrorKind::NotFound,
                },
            };
            (
                kind,
                format!("the Hub revision query failed (HTTP {status}): {message}"),
            )
        }
        crate::dataset::error::DatasetError::Download(error) if error.connection_failed => (
            RemoteErrorKind::ConnectionFailed,
            format!("the Hub connection failed ({error})"),
        ),
        crate::dataset::error::DatasetError::Download(error) if network => (
            RemoteErrorKind::Transient,
            format!("the Hub transport failed ({error})"),
        ),
        crate::dataset::error::DatasetError::Transient(message) => {
            (RemoteErrorKind::Transient, message)
        }
        other => (RemoteErrorKind::ManifestInvalid, other.to_string()),
    };
    let hint = "Check the reference, your HF_TOKEN, and network access";
    if network {
        RemoteError::network(display, kind, RemoteStage::Access, what, hint)
    } else {
        RemoteError::new(display, kind, RemoteStage::Access, what, hint)
    }
}

fn is_safe_repo_path(path: &str) -> bool {
    let bytes = path.as_bytes();
    let has_windows_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    !path.is_empty()
        && path != "."
        && !path.contains('\\')
        && !path.starts_with('/')
        && !has_windows_drive
        && !path.split('/').any(|part| part.is_empty() || part == "..")
}

fn is_safe_hf_cache_path(path: &str) -> bool {
    is_safe_repo_path(path)
        && Path::new(path).components().all(|component| {
            let name = component.as_os_str().to_string_lossy();
            !name.contains(':') && !is_dos_device_name(&name)
        })
}

fn join_repo_path(base: &str, name: &str) -> String {
    match (base.trim_matches('/'), name.trim_matches('/')) {
        ("", name) => name.to_owned(),
        (base, "") => base.to_owned(),
        (base, name) => format!("{base}/{name}"),
    }
}

fn hf_file_url(
    endpoint: &str,
    dataset: &str,
    revision: &str,
    path: &str,
) -> Result<String, crate::dataset::error::DatasetError> {
    crate::dataset::huggingface::dataset_file_url(endpoint, dataset, revision, path)
        .map(|url| url.to_string())
}

fn parent_repo_path(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(parent, _)| parent)
}

fn file_repo_name(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |(_, name)| name)
}

fn is_ignored_repo_name(name: &str) -> bool {
    let lowered = name.to_ascii_lowercase();
    name.starts_with(['.', '_'])
        || lowered.starts_with("readme")
        || lowered == ROOT_MANIFEST_NAME
        || lowered.ends_with(SIDECAR_SUFFIX)
}

/// Select a manifest folder's direct-child Parquet shards, or every recursive
/// file when the folder is not a Parquet dataset.
fn manifest_folder_files(
    folder: &str,
    inventory: &std::collections::BTreeMap<String, Option<u64>>,
    display: &str,
) -> Result<Vec<String>, RemoteError> {
    let direct: Vec<String> = inventory
        .keys()
        .filter(|path| parent_repo_path(path) == folder)
        .map(|path| file_repo_name(path).to_owned())
        .collect();
    if let Some(shards) = select_data_shards(&direct, display)? {
        return Ok(shards
            .into_iter()
            .map(|name| join_repo_path(folder, &name))
            .collect());
    }
    let prefix = format!("{}/", folder.trim_end_matches('/'));
    Ok(inventory
        .keys()
        .filter(|path| path.starts_with(&prefix))
        .cloned()
        .collect())
}

/// Discover push_to_hub and refs/convert/parquet layouts without a manifest.
fn discover_parquet_layout(
    root: &str,
    inventory: &std::collections::BTreeMap<String, Option<u64>>,
    display: &str,
) -> Result<(String, Vec<String>), RemoteError> {
    let mut names_by_folder: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for path in inventory.keys() {
        if is_ignored_repo_name(file_repo_name(path)) {
            continue;
        }
        names_by_folder
            .entry(parent_repo_path(path).to_owned())
            .or_default()
            .push(file_repo_name(path).to_owned());
    }
    let parquet_folders: std::collections::BTreeSet<String> = names_by_folder
        .iter()
        .filter(|(_, names)| {
            names
                .iter()
                .any(|name| name.to_ascii_lowercase().ends_with(".parquet"))
        })
        .map(|(folder, _)| folder.clone())
        .collect();
    let mut folder = root.trim_end_matches('/').to_owned();
    while !parquet_folders.contains(&folder) {
        let mut children: Vec<String> = parquet_folders
            .iter()
            .filter_map(|candidate| child_repo_folder(&folder, candidate))
            .collect();
        children.sort();
        children.dedup();
        if children.is_empty() {
            return Err(missing_hf_layout(display));
        }
        if children.len() > 1 && !children.iter().any(|child| child == "train") {
            return Err(RemoteError::new(
                display,
                RemoteErrorKind::ManifestInvalid,
                RemoteStage::Access,
                format!(
                    "the repository has several datasets under '{folder}' and no {ROOT_MANIFEST_NAME} saying which to use"
                ),
                format!("Point at one of: {}", children.join(", ")),
            ));
        }
        let selected = if children.len() == 1 {
            children[0].as_str()
        } else {
            "train"
        };
        folder = join_repo_path(&folder, selected);
    }
    let names = names_by_folder
        .get(&folder)
        .ok_or_else(|| missing_hf_layout(display))?;
    let shards = select_data_shards(names, display)?.ok_or_else(|| missing_hf_layout(display))?;
    Ok((
        folder.clone(),
        shards
            .into_iter()
            .map(|name| join_repo_path(&folder, &name))
            .collect(),
    ))
}

fn child_repo_folder(root: &str, folder: &str) -> Option<String> {
    let relative = if root.is_empty() {
        folder
    } else {
        folder.strip_prefix(&format!("{root}/"))?
    };
    relative.split('/').next().map(str::to_owned)
}

fn missing_hf_layout(display: &str) -> RemoteError {
    RemoteError::new(
        display,
        RemoteErrorKind::ManifestInvalid,
        RemoteStage::Access,
        format!(
            "the repository has no usable {ROOT_MANIFEST_NAME} or manifest-less Parquet layout"
        ),
        "Point at a data file or ask the publisher to add aiperf.json",
    )
}

/// Select one folder's data shards, preserving publication order and preferring
/// the train split when several Hugging Face split names are present.
fn select_data_shards(names: &[String], display: &str) -> Result<Option<Vec<String>>, RemoteError> {
    let data: Vec<String> = names
        .iter()
        .filter(|name| !is_ignored_repo_name(name))
        .cloned()
        .collect();
    if data.is_empty()
        || !data
            .iter()
            .all(|name| name.to_ascii_lowercase().ends_with(".parquet"))
    {
        return Ok(None);
    }
    let mut groups: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for name in data {
        groups
            .entry(parquet_split_name(&name))
            .or_default()
            .push(name);
    }
    if groups.len() <= 1 {
        return Ok(groups.into_values().next());
    }
    if let Some(train) = groups.remove("train") {
        return Ok(Some(train));
    }
    Err(RemoteError::new(
        display,
        RemoteErrorKind::ManifestInvalid,
        RemoteStage::Access,
        format!(
            "the Parquet files hold splits {} and none is named 'train'",
            groups.keys().cloned().collect::<Vec<_>>().join(", ")
        ),
        "Point at one split's files",
    ))
}

/// The `<split>-NNNNN-of-NNNNN.parquet` split, or the unnamed group.
fn parquet_split_name(name: &str) -> String {
    if name.len() < ".parquet".len() || !name.to_ascii_lowercase().ends_with(".parquet") {
        return String::new();
    }
    let Some(stem) = name.get(..name.len() - ".parquet".len()) else {
        return String::new();
    };
    let Some((left, total)) = stem.rsplit_once("-of-") else {
        return String::new();
    };
    let Some((split, shard)) = left.rsplit_once('-') else {
        return String::new();
    };
    if split.is_empty()
        || shard.len() != 5
        || total.len() != 5
        || !shard.bytes().all(|byte| byte.is_ascii_digit())
        || !total.bytes().all(|byte| byte.is_ascii_digit())
    {
        return String::new();
    }
    split.to_ascii_lowercase()
}

fn snapshot_root(local: &Path, repo_path: &str, display: &str) -> Result<PathBuf, RemoteError> {
    let mut root = local.to_owned();
    for _ in 0..Path::new(repo_path).components().count() {
        if !root.pop() {
            return Err(RemoteError::new(
                display,
                RemoteErrorKind::UnsafePath,
                RemoteStage::Materialize,
                "the Hugging Face cache path does not contain its repository path",
                "Retry with a fresh AIPERF_DATASET_REMOTE_CACHE_DIR cache",
            ));
        }
    }
    Ok(root)
}

/// Read a downloaded manifest, bounded to the manifest ceiling.
///
/// The read is chunked and stops one chunk past [`crate::dataset::remote::manifest::MAX_MANIFEST_BYTES`],
/// so an object that is far larger than a manifest — a mislabeled data file, or
/// a page served for a path that no longer exists — is refused without first
/// pulling the whole thing into this process. A file at or under the ceiling is
/// returned exactly as `tokio::fs::read` returned it.
async fn read_bounded(path: &Path, display: &str) -> Result<Vec<u8>, RemoteError> {
    use tokio::io::AsyncReadExt;

    let mut file = tokio::fs::File::open(path)
        .await
        .map_err(|error| manifest_read_error(display, &error))?;
    let mut buffer = vec![0u8; 8 * 1024];
    let mut bytes = Vec::new();
    loop {
        let read = file
            .read(&mut buffer)
            .await
            .map_err(|error| manifest_read_error(display, &error))?;
        if read == 0 {
            return Ok(bytes);
        }
        bytes.extend_from_slice(&buffer[..read]);
        if bytes.len() > crate::dataset::remote::manifest::MAX_MANIFEST_BYTES {
            return Err(RemoteError::new(
                display,
                RemoteErrorKind::ManifestInvalid,
                RemoteStage::Access,
                "its manifest is larger than 1 MiB",
                "A manifest is a small JSON document; check the file in the repo",
            ));
        }
    }
}

/// The diagnostic for a manifest that cannot be read back from disk.
fn manifest_read_error(display: &str, error: &std::io::Error) -> RemoteError {
    RemoteError::new(
        display,
        RemoteErrorKind::Transient,
        RemoteStage::Access,
        format!("reading its manifest failed ({error})"),
        "Retry",
    )
}

fn verify_hf_directory_aliases(paths: &[String], display: &str) -> Result<(), RemoteError> {
    let mut folded = std::collections::BTreeMap::<String, &str>::new();
    for path in paths {
        if let Some(previous) = folded.insert(path.to_lowercase(), path)
            && previous != path
        {
            return Err(RemoteError::new(
                display,
                RemoteErrorKind::Incompatible,
                RemoteStage::Access,
                format!(
                    "the Hugging Face directory contains case-insensitive path aliases '{previous}' and '{path}'"
                ),
                "Select one file or ask the publisher to give every sibling a distinct case-insensitive path",
            ));
        }
    }
    Ok(())
}

async fn download_hf_file_with_fetcher(
    context: HfFileContext<'_>,
    path: &str,
    expected_size: Option<u64>,
    snapshot: Option<&str>,
    max_response_body_bytes: Option<u64>,
) -> Result<PathBuf, RemoteError> {
    let HfFileContext {
        cache,
        dataset,
        revision,
        fetcher,
        offline,
    } = context;
    let display = format!("hf://datasets/{dataset}@{revision}/{path}");
    if let Some(local) =
        probe_hf_cached_file(cache, dataset, revision, path, expected_size, snapshot).await?
    {
        return Ok(local);
    }
    if offline {
        return Err(offline_error(
            &display,
            "the Hugging Face file is missing, corrupt, or has an unexpected length in the remote cache",
        ));
    }
    let url = hf_file_url(&cache.hf_endpoint, dataset, revision, path)
        .map_err(|error| hf_metadata_error(&display, error))?;
    let bytes = fetcher
        .fetch_uncached(
            &url,
            aiperf_core::hf_credentials::resolve_hf_token().as_deref(),
            max_response_body_bytes,
        )
        .await
        .map_err(|error| hf_metadata_error(&display, error))?;
    store_hf_file(&context, path, &bytes, expected_size, snapshot, &display).await
}

async fn store_hf_snapshot_file(
    cache: &CacheContext,
    key: &str,
    path: &str,
    bytes: &[u8],
) -> Result<PathBuf, RemoteError> {
    if !is_safe_hf_cache_path(path) {
        return Err(unsafe_cache(
            Path::new(path),
            "the Hugging Face snapshot path is unsafe in the local cache",
        ));
    }
    let local_path = entry_directory(cache, key).join(path);
    write_atomically(cache, &local_path, bytes).await?;
    Ok(local_path)
}

async fn store_hf_file(
    context: &HfFileContext<'_>,
    path: &str,
    bytes: &[u8],
    expected_size: Option<u64>,
    snapshot: Option<&str>,
    display: &str,
) -> Result<PathBuf, RemoteError> {
    let cache = context.cache;
    let dataset = context.dataset;
    let revision = context.revision;
    let sha256 = hex_digest(bytes);
    if let Some(expected) = expected_size
        && bytes.len() as u64 != expected
    {
        return Err(RemoteError::new(
            display,
            RemoteErrorKind::ChecksumMismatch,
            RemoteStage::Materialize,
            format!(
                "the Hugging Face blob is {} bytes but the Hub reports {expected}",
                bytes.len()
            ),
            "Retry; if it persists, the publisher changed the blob",
        ));
    }
    let canonical = format!("hf-file-v1:{}:{dataset}:{path}", cache.endpoint_component());
    let key = format!("{canonical}@{revision}");
    let storage_key = snapshot.map_or_else(
        || key.clone(),
        |target| {
            format!(
                "hf-snapshot-v1:{}:{dataset}:{target}@{revision}",
                cache.endpoint_component()
            )
        },
    );
    let local_path = if snapshot.is_some() {
        store_hf_snapshot_file(cache, &storage_key, path, bytes).await?
    } else {
        store(cache, &storage_key, path, &sha256, bytes).await?
    };
    let entry = CacheEntry {
        canonical: Some(canonical),
        object_key: Some(path.to_owned()),
        data: CachedFile {
            sha256,
            size_bytes: bytes.len() as u64,
            validator: None,
        },
        sidecar: None,
        pinned_ref: Some(format!("hf://datasets/{dataset}@{revision}/{path}")),
        resolved_version: Some(revision.to_owned()),
        format: None,
        root_manifest: false,
        directory: None,
    };
    write_cache_entry(cache, &key, &entry).await?;
    Ok(local_path)
}

async fn probe_hf_cached_file(
    cache: &CacheContext,
    dataset: &str,
    revision: &str,
    path: &str,
    expected_size: Option<u64>,
    snapshot: Option<&str>,
) -> Result<Option<PathBuf>, RemoteError> {
    let display = format!("hf://datasets/{dataset}@{revision}/{path}");
    if !is_safe_hf_cache_path(path) {
        return Err(unsafe_cache(
            Path::new(path),
            "the Hugging Face cache path is not repository-relative",
        ));
    }
    let canonical = format!("hf-file-v1:{}:{dataset}:{path}", cache.endpoint_component());
    let key = format!("{canonical}@{revision}");
    let Some(cached) = read_s3_cache_entry(cache, &key, &canonical).await? else {
        return Ok(None);
    };
    if cached.object_key.as_deref() != Some(path)
        || expected_size.is_some_and(|expected| cached.data.size_bytes != expected)
    {
        return Ok(None);
    }
    let storage_key = snapshot.map_or_else(
        || key.clone(),
        |target| {
            format!(
                "hf-snapshot-v1:{}:{dataset}:{target}@{revision}",
                cache.endpoint_component()
            )
        },
    );
    let local_path = if snapshot.is_some() {
        entry_directory(cache, &storage_key).join(path)
    } else {
        data_path(cache, &storage_key, path, &cached.data.sha256)
    };
    Ok(
        verify_cached_file(cache, &local_path, &cached.data, &display)
            .await
            .then_some(local_path),
    )
}

/// The format the run will use: an authored `--custom-dataset-type` and a
/// manifest's `format` must agree.
fn reconcile_format(
    display: &str,
    authored_format: Option<&str>,
    manifest: Option<&Manifest>,
) -> Result<Option<String>, RemoteError> {
    let authored = authored_format
        .filter(|value| !value.is_empty())
        .map(aiperf_core::registry::registry_id::normalize_ident);
    let declared = manifest
        .and_then(|manifest| manifest.format.as_deref())
        .map(aiperf_core::registry::registry_id::normalize_ident);
    match (authored, declared) {
        (Some(authored), Some(declared)) if authored != declared => Err(RemoteError::new(
            display,
            RemoteErrorKind::Incompatible,
            RemoteStage::Access,
            format!(
                "its manifest declares format '{declared}', but --custom-dataset-type is \
                 '{authored}'"
            ),
            "Pass the format the manifest declares, or drop --custom-dataset-type",
        )),
        (authored, declared) => Ok(authored.or(declared)),
    }
}

fn enforce_remote_graph_execution(
    display: &str,
    format: Option<&str>,
    constraints: &ResolveConstraints<'_>,
) -> Result<(), RemoteError> {
    if let Some(format) = format {
        crate::input::dataset_input::validate_remote_graph_family(format).map_err(|error| {
            RemoteError::new(
                display,
                RemoteErrorKind::Incompatible,
                RemoteStage::Access,
                error.to_string(),
                "Use dag_jsonl, weka_trace, or tracelab for a remote graph input",
            )
        })?;
    }
    if format == Some("dag_jsonl") && !constraints.authored_profiling_stop {
        return Err(RemoteError::new(
            display,
            RemoteErrorKind::Incompatible,
            RemoteStage::Access,
            "a remote dag_jsonl dataset requires an explicit stop condition",
            "Pass --request-count, --num-conversations, or --benchmark-duration",
        ));
    }
    Ok(())
}

fn check_constraints(
    display: &str,
    manifest: Option<&Manifest>,
    constraints: ResolveConstraints<'_>,
) -> Result<(), RemoteError> {
    let (Some(manifest), Some(endpoint_type)) = (manifest, constraints.endpoint_type) else {
        return Ok(());
    };
    manifest.check_compatibility(
        display,
        endpoint_type,
        constraints.max_context_length,
        constraints.aiperf_version,
    )
}

fn verify_declared_digest(
    reference: &str,
    manifest: Option<&Manifest>,
    actual: &str,
    data_is_dir: bool,
) -> Result<(), RemoteError> {
    let Some(declared) = manifest.and_then(|manifest| manifest.sha256.as_deref()) else {
        return Ok(());
    };
    if data_is_dir {
        // `tracing`'s macro expansion imports a `display` function, so a value
        // bound to that name is shadowed inside the macro; the parameter is
        // named `reference` and recorded with the `%` sigil for its text.
        tracing::warn!(
            reference = %reference,
            "the manifest declares a sha256, but its data is a folder; sha256 is checked for \
             single files only, so these files are not verified"
        );
        return Ok(());
    }
    if declared == actual {
        return Ok(());
    }
    Err(RemoteError::new(
        reference,
        RemoteErrorKind::ChecksumMismatch,
        RemoteStage::Materialize,
        format!("the downloaded file's sha256 is {actual}, but its manifest declares {declared}"),
        "Retry; if it persists, the publisher's file or manifest is wrong",
    ))
}

fn http_error(display: &str, error: crate::dataset::error::DatasetError) -> RemoteError {
    let stage = if matches!(
        &error,
        crate::dataset::error::DatasetError::ResponseBodyLimit(_)
    ) {
        RemoteStage::Materialize
    } else {
        RemoteStage::Access
    };
    http_error_at(display, error, stage)
}

fn http_error_at(
    display: &str,
    error: crate::dataset::error::DatasetError,
    stage: RemoteStage,
) -> RemoteError {
    let network = matches!(
        &error,
        crate::dataset::error::DatasetError::Download(error)
            if is_deferrable_download_error(error)
    );
    let (kind, what) = match &error {
        crate::dataset::error::DatasetError::Download(download) if download.connection_failed => (
            RemoteErrorKind::ConnectionFailed,
            format!("the connection failed ({error})"),
        ),
        crate::dataset::error::DatasetError::Download(error)
            if error
                .code
                .is_some_and(|code| (300..400).contains(&code) && code != 304) =>
        {
            return RemoteError::new(
                display,
                RemoteErrorKind::NotFound,
                stage,
                "the dataset redirect was refused",
                "Download the file yourself and load the local copy with --input-file",
            );
        }
        crate::dataset::error::DatasetError::ResponseBodyLimit(message) => (
            RemoteErrorKind::NotFound,
            format!("the response body exceeds the 8 GiB dataset limit ({message})"),
        ),
        crate::dataset::error::DatasetError::HttpStatus { status, .. } => match status {
            401 => (
                RemoteErrorKind::AuthDenied,
                "the server denied access (HTTP 401)".to_owned(),
            ),
            403 => (
                RemoteErrorKind::AuthDenied,
                "the server denied access (HTTP 403)".to_owned(),
            ),
            404 | 410 => (
                RemoteErrorKind::NotFound,
                format!("the server returned HTTP {status}"),
            ),
            429 | 500..=599 => (
                RemoteErrorKind::Transient,
                format!("the server is unavailable (HTTP {status})"),
            ),
            other => (
                RemoteErrorKind::NotFound,
                format!("the server returned HTTP {other}"),
            ),
        },
        _ => (
            RemoteErrorKind::Transient,
            format!("the download failed ({error})"),
        ),
    };
    let remedy = if matches!(
        kind,
        RemoteErrorKind::AuthDenied | RemoteErrorKind::AuthMissing
    ) {
        "Check URL userinfo credentials or HF_TOKEN for Hugging Face, confirm repository access, and retry"
    } else {
        "Check the reference and retry"
    };
    if network {
        RemoteError::network(display, kind, stage, what, remedy)
    } else {
        RemoteError::new(display, kind, stage, what, remedy)
    }
}

/// Schema version of a cache entry's `entry.json`.
///
/// An entry written by another schema version is a miss, so a superseded or
/// foreign entry is re-downloaded instead of served.
const CACHE_ENTRY_VERSION: u32 = 1;

/// Metadata file name inside a reference's cache entry directory.
const CACHE_ENTRY_FILE: &str = "entry.json";

/// One cached file described by a cache entry.
///
/// The file name is not recorded: it is derived from the reference's URL name
/// and this digest, so a tampered entry cannot point the resolver at a path
/// outside its own directory.
#[derive(Clone, Debug, Eq, PartialEq)]
struct CachedFile {
    /// Lowercase hex sha256 of the cached bytes.
    sha256: String,
    /// Cached byte length.
    size_bytes: u64,
    /// HTTP validator (`etag:...` / `lm:...|...`) the origin sent, when any.
    validator: Option<String>,
}

impl CachedFile {
    /// Describe `bytes` under `validator`.
    fn for_bytes(bytes: &[u8], validator: Option<String>) -> Self {
        Self {
            sha256: hex_digest(bytes),
            size_bytes: bytes.len() as u64,
            validator,
        }
    }
}

/// Metadata describing a reference's cached data and sidecar.
#[derive(Clone, Debug, Eq, PartialEq)]
struct CacheEntry {
    /// Canonical reference identity that owns this entry, when the source is S3.
    canonical: Option<String>,
    /// Actual S3 object key, including a root manifest's selected target.
    object_key: Option<String>,
    /// The cached data object.
    data: CachedFile,
    /// The sidecar or root manifest, when the origin served one.
    sidecar: Option<CachedFile>,
    /// Pinned reference for versioned S3 entries.
    pinned_ref: Option<String>,
    /// Origin version for versioned S3 entries.
    resolved_version: Option<String>,
    /// Effective format, including an authored format with no manifest.
    format: Option<String>,
    /// Whether `sidecar` is a root manifest rather than a sidecar.
    root_manifest: bool,
    /// A manifest-selected directory and its complete file set.
    directory: Option<CachedDirectory>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CachedDirectory {
    target: String,
    files: Vec<CachedRepoFile>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CachedRepoFile {
    path: String,
    file: CachedFile,
}

/// The cache entry directory for a reference's canonical key.
fn entry_directory(cache: &CacheContext, key: &str) -> PathBuf {
    cache.root().join(hex_digest(key.as_bytes()))
}

/// The content-addressed data file path for `key`.
fn data_path(cache: &CacheContext, key: &str, name: &str, sha256: &str) -> PathBuf {
    entry_directory(cache, key).join(cached_file_name(name, sha256))
}

/// The content-addressed sidecar file path for `key`.
fn sidecar_path(cache: &CacheContext, key: &str, sha256: &str) -> PathBuf {
    entry_directory(cache, key).join(format!("sidecar.{sha256}.json"))
}

/// The metadata file path for `key`.
fn metadata_path(cache: &CacheContext, key: &str) -> PathBuf {
    entry_directory(cache, key).join(CACHE_ENTRY_FILE)
}

/// Cache metadata is a small document, never an unbounded allocation.
const MAX_CACHE_ENTRY_BYTES: u64 = 1024 * 1024;

/// Read a reference's cache entry metadata, or `None` when it is absent,
/// unsafe, oversized, unreadable, or written by another schema version.
///
/// An untrusted cache root or ancestor is different from an unusable entry:
/// the former is an actionable unsafe-path error, never a reason to continue
/// into a cache namespace another principal can replace.
async fn read_cache_entry(
    cache: &CacheContext,
    key: &str,
) -> Result<Option<CacheEntry>, RemoteError> {
    let cache = cache.clone();
    let path = metadata_path(&cache, key);
    tokio::task::spawn_blocking(move || {
        let Some((directory, name)) = open_cache_parent(&cache, &path, false)? else {
            return Ok(None);
        };
        let Ok(file) = aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, &name)
        else {
            return Ok(None);
        };
        if !cached_file_is_private(&file) {
            return Ok(None);
        }
        let Ok(raw) =
            aiperf_core::fsio::artifact_file::read_open_file_bounded(file, MAX_CACHE_ENTRY_BYTES)
        else {
            return Ok(None);
        };
        let value: serde_json::Value = match serde_json::from_slice(&raw) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        Ok(entry_from_value(&value))
    })
    .await
    .map_err(|error| cache_task_error("reading cache metadata", error))?
}

/// Read an S3 entry only when both its canonical identity and exact resolved
/// version agree with the derived key. A latest pointer is only a hint: a
/// planted or stale pointer cannot make another reference's bytes authoritative.
async fn read_s3_cache_entry(
    cache: &CacheContext,
    key: &str,
    canonical: &str,
) -> Result<Option<CacheEntry>, RemoteError> {
    let prefix = format!("{canonical}@");
    let Some(version) = key.strip_prefix(&prefix).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    Ok(read_cache_entry(cache, key).await?.filter(|entry| {
        entry.canonical.as_deref() == Some(canonical)
            && entry.resolved_version.as_deref() == Some(version)
    }))
}

/// Write a reference's cache entry metadata atomically.
async fn write_cache_entry(
    cache: &CacheContext,
    key: &str,
    entry: &CacheEntry,
) -> Result<(), RemoteError> {
    let bytes = serde_json::to_vec(&entry_to_value(entry)).map_err(|error| {
        RemoteError::new(
            &metadata_path(cache, key).display().to_string(),
            RemoteErrorKind::Transient,
            RemoteStage::Materialize,
            format!("encoding the cache entry failed ({error})"),
            "Retry",
        )
    })?;
    write_atomically(cache, &metadata_path(cache, key), &bytes).await
}

async fn write_latest_s3_version(
    cache: &CacheContext,
    canonical: &str,
    cache_key: &str,
) -> Result<(), RemoteError> {
    let path = entry_directory(cache, canonical).join("latest.json");
    let bytes =
        serde_json::to_vec(&serde_json::json!({"cache_key": cache_key})).map_err(|error| {
            store_message(
                &path,
                format!("encoding the latest S3 version pointer failed ({error})"),
            )
        })?;
    write_atomically(cache, &path, &bytes).await
}

async fn read_latest_s3_version(
    cache: &CacheContext,
    canonical: &str,
) -> Result<Option<String>, RemoteError> {
    let cache = cache.clone();
    let path = entry_directory(&cache, canonical).join("latest.json");
    let canonical = canonical.to_owned();
    tokio::task::spawn_blocking(move || {
        let Some((directory, name)) = open_cache_parent(&cache, &path, false)? else {
            return Ok(None);
        };
        let Ok(file) = aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, &name)
        else {
            return Ok(None);
        };
        if !cached_file_is_private(&file) {
            return Ok(None);
        }
        let Ok(bytes) = aiperf_core::fsio::artifact_file::read_open_file_bounded(file, 4096) else {
            return Ok(None);
        };
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            return Ok(None);
        };
        let prefix = format!("{canonical}@");
        Ok(value
            .get("cache_key")
            .and_then(serde_json::Value::as_str)
            .and_then(|key| key.strip_prefix(&prefix))
            .filter(|version| !version.is_empty())
            .map(|version| format!("{prefix}{version}")))
    })
    .await
    .map_err(|error| cache_task_error("reading the latest S3 version", error))?
}

/// Serialize a cache entry to JSON.
fn entry_to_value(entry: &CacheEntry) -> serde_json::Value {
    let mut object = serde_json::Map::new();
    object.insert(
        "version".to_owned(),
        serde_json::Value::from(CACHE_ENTRY_VERSION),
    );
    if let Some(canonical) = &entry.canonical {
        object.insert("canonical".to_owned(), canonical.clone().into());
    }
    if let Some(object_key) = &entry.object_key {
        object.insert("object_key".to_owned(), object_key.clone().into());
    }
    object.insert("data".to_owned(), file_to_value(&entry.data));
    if let Some(sidecar) = &entry.sidecar {
        object.insert("sidecar".to_owned(), file_to_value(sidecar));
    }
    if let Some(pinned_ref) = &entry.pinned_ref {
        object.insert("pinned_ref".to_owned(), pinned_ref.clone().into());
    }
    if let Some(resolved_version) = &entry.resolved_version {
        object.insert(
            "resolved_version".to_owned(),
            resolved_version.clone().into(),
        );
    }
    if let Some(format) = &entry.format {
        object.insert("format".to_owned(), format.clone().into());
    }
    if entry.root_manifest {
        object.insert("root_manifest".to_owned(), true.into());
    }
    if let Some(directory) = &entry.directory {
        object.insert(
            "directory".to_owned(),
            serde_json::json!({
                "target": directory.target,
                "files": directory.files.iter().map(|file| {
                    serde_json::json!({"path": file.path, "file": file_to_value(&file.file)})
                }).collect::<Vec<_>>(),
            }),
        );
    }
    serde_json::Value::Object(object)
}

/// Serialize one cached file to JSON.
fn file_to_value(file: &CachedFile) -> serde_json::Value {
    let mut object = serde_json::Map::new();
    object.insert(
        "sha256".to_owned(),
        serde_json::Value::from(file.sha256.clone()),
    );
    object.insert(
        "size_bytes".to_owned(),
        serde_json::Value::from(file.size_bytes),
    );
    if let Some(validator) = &file.validator {
        object.insert(
            "validator".to_owned(),
            serde_json::Value::from(validator.clone()),
        );
    }
    serde_json::Value::Object(object)
}

/// Parse a cache entry, or `None` when its shape or version is not this build's.
fn entry_from_value(value: &serde_json::Value) -> Option<CacheEntry> {
    let object = value.as_object()?;
    if object.get("version")?.as_u64()? != u64::from(CACHE_ENTRY_VERSION) {
        return None;
    }
    let data = file_from_value(object.get("data")?)?;
    let sidecar = match object.get("sidecar") {
        None | Some(serde_json::Value::Null) => None,
        Some(value) => Some(file_from_value(value)?),
    };
    let pinned_ref = optional_cache_string(object.get("pinned_ref"))?;
    let resolved_version = optional_cache_string(object.get("resolved_version"))?;
    let format = optional_cache_string(object.get("format"))?;
    let root_manifest = object
        .get("root_manifest")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let directory = match object.get("directory") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Object(directory)) => {
            let target = required_cache_string(directory.get("target"))?;
            let files = directory
                .get("files")?
                .as_array()?
                .iter()
                .map(|entry| {
                    let path = required_cache_string(entry.get("path"))?;
                    let file = file_from_value(entry.get("file")?)?;
                    Some(CachedRepoFile { path, file })
                })
                .collect::<Option<Vec<_>>>()?;
            if files.is_empty() {
                return None;
            }
            Some(CachedDirectory { target, files })
        }
        Some(_) => return None,
    };
    Some(CacheEntry {
        canonical: optional_cache_string(object.get("canonical"))?,
        object_key: optional_cache_string(object.get("object_key"))?,
        data,
        sidecar,
        pinned_ref,
        resolved_version,
        format,
        root_manifest,
        directory,
    })
}

fn optional_cache_string(value: Option<&serde_json::Value>) -> Option<Option<String>> {
    match value {
        None | Some(serde_json::Value::Null) => Some(None),
        Some(serde_json::Value::String(value)) => Some(Some(value.clone())),
        Some(_) => None,
    }
}

fn required_cache_string(value: Option<&serde_json::Value>) -> Option<String> {
    optional_cache_string(value)
        .flatten()
        .filter(|value| !value.is_empty())
}

/// Parse one cached file. A malformed validator is dropped rather than
/// rejecting the entry: the bytes are still usable, just unversioned, so the
/// next run re-downloads them.
fn file_from_value(value: &serde_json::Value) -> Option<CachedFile> {
    let object = value.as_object()?;
    let sha256 = object.get("sha256")?.as_str()?.to_owned();
    if !is_lowercase_hex_digest(&sha256) {
        return None;
    }
    let size_bytes = object.get("size_bytes")?.as_u64()?;
    let validator = match object.get("validator") {
        None | Some(serde_json::Value::Null) => None,
        Some(value) => value
            .as_str()
            .filter(|validator| is_safe_validator(validator))
            .map(str::to_owned),
    };
    Some(CachedFile {
        sha256,
        size_bytes,
        validator,
    })
}

/// Whether `value` is a lowercase hex sha256.
fn is_lowercase_hex_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Whether a validator can be spelled as a request header without splitting it.
fn is_safe_validator(validator: &str) -> bool {
    if validator.contains(['\r', '\n']) {
        return false;
    }
    if let Some(etag) = validator.strip_prefix("etag:") {
        return !etag.is_empty();
    }
    if let Some(rest) = validator.strip_prefix("lm:") {
        let (last_modified, _length) = rest.rsplit_once('|').unwrap_or((rest, ""));
        return !last_modified.is_empty();
    }
    false
}

/// Whether an opened cache leaf is private to this user and not a hardlink.
#[cfg(unix)]
fn cached_file_is_private(file: &std::fs::File) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Ok(metadata) = file.metadata() else {
        return false;
    };
    // SAFETY: `geteuid` takes no arguments and cannot fail.
    let effective_uid = unsafe { libc::geteuid() };
    metadata.is_file()
        && metadata.uid() == effective_uid
        && metadata.mode() & 0o022 == 0
        && metadata.nlink() == 1
}

#[cfg(not(unix))]
fn cached_file_is_private(file: &std::fs::File) -> bool {
    file.metadata().is_ok_and(|metadata| metadata.is_file())
}

/// Whether a cached file still matches its recorded length and digest.
async fn verify_cached_file(
    cache: &CacheContext,
    path: &Path,
    expected: &CachedFile,
    _display: &str,
) -> bool {
    let cache = cache.clone();
    let path = path.to_owned();
    let expected = expected.clone();
    tokio::task::spawn_blocking(move || {
        let Ok(parent) = open_cache_parent(&cache, &path, false) else {
            return false;
        };
        let Some((directory, name)) = parent else {
            return false;
        };
        let Ok(file) = aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, &name)
        else {
            return false;
        };
        if !cached_file_is_private(&file) {
            return false;
        }
        let Ok(metadata) = file.metadata() else {
            return false;
        };
        if metadata.len() != expected.size_bytes {
            return false;
        }
        digest_open_file(file).is_ok_and(|actual| actual == expected.sha256)
    })
    .await
    .unwrap_or(false)
}

/// Read a cached sidecar back, bounded and verified against its recorded digest.
async fn read_verified_cached_file(
    cache: &CacheContext,
    path: &Path,
    expected: &CachedFile,
    display: &str,
) -> Option<Vec<u8>> {
    read_verified_cached_file_with_limit(
        cache,
        path,
        expected,
        display,
        crate::dataset::remote::manifest::MAX_MANIFEST_BYTES as u64,
    )
    .await
}

async fn read_verified_cached_file_with_limit(
    cache: &CacheContext,
    path: &Path,
    expected: &CachedFile,
    _display: &str,
    limit: u64,
) -> Option<Vec<u8>> {
    let cache = cache.clone();
    let path = path.to_owned();
    let expected = expected.clone();
    tokio::task::spawn_blocking(move || {
        let (directory, name) = open_cache_parent(&cache, &path, false).ok().flatten()?;
        let file =
            aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, &name).ok()?;
        if !cached_file_is_private(&file) {
            return None;
        }
        let metadata = file.metadata().ok()?;
        if metadata.len() != expected.size_bytes {
            return None;
        }
        let bytes = aiperf_core::fsio::artifact_file::read_open_file_bounded(file, limit).ok()?;
        (hex_digest(&bytes) == expected.sha256).then_some(bytes)
    })
    .await
    .ok()
    .flatten()
}

/// Write `bytes` under `<cache>/remote/<key>/<stem>.<sha256>.<ext>` and return
/// that path.
///
/// The file name carries the content digest, so the bytes the loader opens are
/// the bytes whose digest was verified: a concurrent run of the same reference
/// with different content publishes a different name instead of renaming over
/// the file this run is about to read. The original extension stays LAST: the
/// loader dispatches on it (`probe_file`), so `trace.parquet` must not become
/// `trace.parquet.<hex>` — that would JSON-probe a Parquet file and fail.
trait IntoCacheBytes {
    fn into_cache_bytes(self) -> Bytes;
}

impl IntoCacheBytes for Bytes {
    fn into_cache_bytes(self) -> Bytes {
        self
    }
}

impl IntoCacheBytes for &Bytes {
    fn into_cache_bytes(self) -> Bytes {
        self.clone()
    }
}

impl IntoCacheBytes for Vec<u8> {
    fn into_cache_bytes(self) -> Bytes {
        self.into()
    }
}

impl IntoCacheBytes for &Vec<u8> {
    fn into_cache_bytes(self) -> Bytes {
        Bytes::copy_from_slice(self)
    }
}

impl IntoCacheBytes for &[u8] {
    fn into_cache_bytes(self) -> Bytes {
        Bytes::copy_from_slice(self)
    }
}

impl<const N: usize> IntoCacheBytes for &[u8; N] {
    fn into_cache_bytes(self) -> Bytes {
        Bytes::copy_from_slice(self)
    }
}

async fn store(
    cache: &CacheContext,
    key: &str,
    name: &str,
    digest: &str,
    bytes: impl IntoCacheBytes,
) -> Result<PathBuf, RemoteError> {
    let bytes = bytes.into_cache_bytes();
    if name.contains('/') {
        for component in Path::new(name).components() {
            let std::path::Component::Normal(component) = component else {
                return Err(store_message(
                    Path::new(name),
                    "the repository path is not relative",
                ));
            };
            let component = component.to_string_lossy();
            if component.is_empty()
                || component == "."
                || component == ".."
                || component.contains(['\\', ':'])
                || is_dos_device_name(&component)
            {
                return Err(store_message(
                    Path::new(name),
                    "the repository path contains a component that is unsafe in the local cache",
                ));
            }
        }
    }
    let path = data_path(cache, key, name, digest);
    write_atomically(cache, &path, bytes).await?;
    Ok(path)
}

fn is_dos_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).to_ascii_uppercase();
    match stem.as_str() {
        "CON" | "PRN" | "AUX" | "NUL" => true,
        _ => stem
            .strip_prefix("COM")
            .or_else(|| stem.strip_prefix("LPT"))
            .is_some_and(|suffix| {
                suffix.len() == 1 && suffix.as_bytes()[0].is_ascii_digit() && suffix != "0"
            }),
    }
}

/// Write `bytes` to `path` through a uniquely named temporary in the same
/// directory, so a reader never observes a partially written file.
///
/// The parent is opened through trusted, retained directory custody. Staging
/// uses create-new/no-follow and publication uses a descriptor-relative rename,
/// so neither a replaced ancestor nor a planted staging link can redirect the
/// write. A failed write or rename removes only the staging entry itself.
async fn write_atomically(
    cache: &CacheContext,
    path: &Path,
    bytes: impl IntoCacheBytes,
) -> Result<(), RemoteError> {
    let cache = cache.clone();
    let path = path.to_owned();
    let bytes = bytes.into_cache_bytes();
    tokio::task::spawn_blocking(move || {
        let suffix = unique_suffix().to_string();
        write_atomically_with_suffix(&cache, &path, &bytes, &suffix)
    })
    .await
    .map_err(|error| cache_task_error("writing a cached download", error))?
}

const MAX_CACHE_COMPONENT_BYTES: usize = 255;

fn utf8_prefix(value: &str, max_bytes: usize) -> &str {
    if value.len() <= max_bytes {
        return value;
    }
    let mut end = max_bytes;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

/// The content-addressed cache file name: `<stem>.<digest>.<ext>`, keeping the
/// original extension last so the loader's extension dispatch still sees it.
/// The stem yields enough bytes for the digest and extension to fit one common
/// filesystem component; staging names are independent of the object name.
fn cached_file_name(name: &str, digest: &str) -> String {
    let path = Path::new(name);
    let file_name = path.file_name().unwrap_or_default();
    let file_path = Path::new(file_name);
    let cached = match (file_path.file_stem(), file_path.extension()) {
        (Some(stem), Some(extension)) if !stem.is_empty() && !extension.is_empty() => {
            let stem = stem.to_string_lossy();
            let extension = extension.to_string_lossy();
            let suffix = format!(".{digest}.{extension}");
            if suffix.len() < MAX_CACHE_COMPONENT_BYTES {
                format!(
                    "{}{suffix}",
                    utf8_prefix(&stem, MAX_CACHE_COMPONENT_BYTES - suffix.len())
                )
            } else {
                digest.to_owned()
            }
        }
        _ => {
            let file_name = file_name.to_string_lossy();
            let suffix = format!(".{digest}");
            format!(
                "{}{suffix}",
                utf8_prefix(&file_name, MAX_CACHE_COMPONENT_BYTES - suffix.len())
            )
        }
    };
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(|parent| parent.join(&cached).to_string_lossy().into_owned())
        .unwrap_or(cached)
}

/// A per-call suffix for a temp file name.
fn unique_suffix() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or_default()
}

/// Write one cache file with a caller-supplied staging suffix.
///
/// Keeping the suffix injectable makes the create-new staging-link control
/// deterministic without adding a test-only production switch.
fn write_atomically_with_suffix(
    cache: &CacheContext,
    path: &Path,
    bytes: &[u8],
    suffix: &str,
) -> Result<(), RemoteError> {
    let Some((directory, name)) = open_cache_parent(cache, path, true)? else {
        return Err(store_message(path, "the cache entry directory is absent"));
    };
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    write_in_open_directory(&directory, parent, &name, bytes, suffix)
}

fn write_in_open_directory(
    directory: &std::fs::File,
    parent: &Path,
    name: &str,
    bytes: &[u8],
    suffix: &str,
) -> Result<(), RemoteError> {
    let temporary = format!(".aiperf-remote-{}.{}.tmp", std::process::id(), suffix);
    let destination = parent.join(name);
    let mut file = create_staging_file(directory, parent, &temporary)
        .map_err(|error| store_message(parent, error))?;
    let result = (|| -> Result<(), RemoteError> {
        use std::io::Write;
        file.write_all(bytes)
            .map_err(|error| store_error(parent, error))?;
        file.sync_all()
            .map_err(|error| store_error(parent, error))?;
        rename_cache_entry(directory, parent, &temporary, name)
            .map_err(|error| store_error(&destination, error))?;
        Ok(())
    })();
    if result.is_err() {
        remove_staging_file(directory, parent, &temporary);
    }
    result
}

#[cfg(unix)]
fn create_staging_file(
    directory: &std::fs::File,
    _parent: &Path,
    name: &str,
) -> Result<std::fs::File, String> {
    aiperf_core::fsio::artifact_file::create_new_file_at(directory, name)
        .map_err(|error| error.to_string())
}

#[cfg(not(unix))]
fn create_staging_file(
    _directory: &std::fs::File,
    parent: &Path,
    name: &str,
) -> Result<std::fs::File, String> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(parent.join(name))
        .map_err(|error| error.to_string())
}

#[cfg(unix)]
fn rename_cache_entry(
    directory: &std::fs::File,
    _parent: &Path,
    from: &str,
    to: &str,
) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    let from = std::ffi::CString::new(from)?;
    let to = std::ffi::CString::new(to)?;
    // SAFETY: both names are live, NUL-terminated single components and the
    // retained directory descriptor remains valid for the call. `renameat`
    // replaces a destination link itself rather than following its target.
    if unsafe {
        libc::renameat(
            directory.as_raw_fd(),
            from.as_ptr(),
            directory.as_raw_fd(),
            to.as_ptr(),
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(unix))]
fn rename_cache_entry(
    _directory: &std::fs::File,
    parent: &Path,
    from: &str,
    to: &str,
) -> std::io::Result<()> {
    std::fs::rename(parent.join(from), parent.join(to))
}

#[cfg(unix)]
fn remove_staging_file(directory: &std::fs::File, _parent: &Path, name: &str) {
    let _ = aiperf_core::fsio::artifact_file::remove_file_at(directory, name);
}

#[cfg(not(unix))]
fn remove_staging_file(_directory: &std::fs::File, parent: &Path, name: &str) {
    let _ = std::fs::remove_file(parent.join(name));
}

/// Open the entry directory and file name for one path inside the cache.
///
/// Entry corruption is a miss on reads. Root/ancestor distrust is always an
/// error; treating it as a miss would let resolution continue in a namespace
/// whose contents another principal can replace.
fn open_cache_parent(
    cache: &CacheContext,
    path: &Path,
    create: bool,
) -> Result<Option<(std::fs::File, String)>, RemoteError> {
    let root = cache.root().to_owned();
    let relative = path
        .strip_prefix(&root)
        .map_err(|_| store_message(path, "the derived cache path escaped its configured root"))?;
    let mut components = relative.components();
    let Some(std::path::Component::Normal(entry)) = components.next() else {
        return Err(store_message(
            path,
            "the derived cache path has no entry directory",
        ));
    };
    let mut directories = vec![entry.to_owned()];
    let mut name = None;
    for component in components {
        let std::path::Component::Normal(component) = component else {
            return Err(store_message(
                path,
                "the derived cache path has an invalid component",
            ));
        };
        if let Some(previous) = name.replace(component.to_owned()) {
            directories.push(previous);
        }
    }
    let Some(name) = name else {
        return Err(store_message(
            path,
            "the derived cache path has no file name",
        ));
    };
    let Some(root) = open_trusted_cache_root(cache, create)? else {
        return Ok(None);
    };
    let mut directory = root;
    let mut visited = cache.root().to_owned();
    for component in directories {
        visited.push(&component);
        let Some(child) = open_private_cache_child(&directory, &component, &visited, create)?
        else {
            return Ok(None);
        };
        directory = child;
    }
    Ok(Some((directory, name.to_string_lossy().into_owned())))
}

/// Classify an entry-open failure without relying on a metadata check for
/// authority. The no-follow open enforces the boundary; this only distinguishes
/// a planted link from ordinary entry corruption for error/report ordering.
fn cache_entry_is_link(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink())
}

/// Open or privately create one child directory beneath retained custody.
fn open_private_cache_child(
    parent: &std::fs::File,
    name: &std::ffi::OsStr,
    path: &Path,
    create: bool,
) -> Result<Option<std::fs::File>, RemoteError> {
    let directory = match aiperf_core::fsio::artifact_file::open_directory_at(parent, name) {
        Ok(directory) => directory,
        Err(error) if create && io_error_kind(&error) == Some(std::io::ErrorKind::NotFound) => {
            match aiperf_core::fsio::artifact_file::create_private_directory_at(
                parent,
                &name.to_string_lossy(),
            ) {
                Ok(directory) => directory,
                Err(create_error)
                    if io_error_kind(&create_error) == Some(std::io::ErrorKind::AlreadyExists) =>
                {
                    aiperf_core::fsio::artifact_file::open_directory_at(parent, name).map_err(
                        |error| {
                            if cache_entry_is_link(path) {
                                unsafe_cache(
                                    path,
                                    format!("opening the cache entry without following links failed ({error})"),
                                )
                            } else {
                                store_message(path, format!("opening the cache entry failed ({error})"))
                            }
                        },
                    )?
                }
                Err(error) => {
                    return Err(store_message(
                        path,
                        format!("creating the private cache entry failed ({error})"),
                    ));
                }
            }
        }
        Err(error) if !create && io_error_kind(&error) == Some(std::io::ErrorKind::NotFound) => {
            return Ok(None);
        }
        Err(error) => {
            if cache_entry_is_link(path) {
                return Err(unsafe_cache(
                    path,
                    format!("opening the cache entry without following links failed ({error})"),
                ));
            }
            if !create {
                return Ok(None);
            }
            return Err(store_message(
                path,
                format!("opening the cache entry failed ({error})"),
            ));
        }
    };
    if let Err(error) = verify_cache_entry(&directory) {
        return Err(unsafe_cache(path, error));
    }
    Ok(Some(directory))
}

const DOWNLOAD_LOCK_TIMEOUT_SECONDS: u64 = 1800;

#[derive(Debug)]
struct DownloadLock {
    #[cfg(unix)]
    file: std::fs::File,
    #[cfg(not(unix))]
    path: PathBuf,
}

impl Drop for DownloadLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            // SAFETY: the descriptor is live and owned by this guard; unlocking
            // it cannot invalidate memory or another descriptor.
            unsafe {
                libc::flock(std::os::fd::AsRawFd::as_raw_fd(&self.file), libc::LOCK_UN);
            }
        }
        #[cfg(not(unix))]
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

const DOWNLOAD_LOCK_TIMEOUT_MESSAGE: &str = "another process holds the dataset download lock";

async fn acquire_download_lock(
    cache: &CacheContext,
    key: &str,
) -> Result<DownloadLock, RemoteError> {
    acquire_download_lock_with_limit(cache, key, DOWNLOAD_LOCK_TIMEOUT_SECONDS).await
}

/// Acquire one reference's cross-process lock, polling without holding a lock
/// between attempts so cancelling the future cannot strand an acquired guard.
async fn acquire_download_lock_with_limit(
    cache: &CacheContext,
    key: &str,
    limit_seconds: u64,
) -> Result<DownloadLock, RemoteError> {
    let path = entry_directory(cache, key).join(".download.lock");
    let Some(root) = open_trusted_cache_root(cache, true)? else {
        return Err(store_message(&path, "the cache root is absent"));
    };
    let entry = hex_digest(key.as_bytes());
    let entry_path = entry_directory(cache, key);
    let Some(_entry) =
        open_private_cache_child(&root, std::ffi::OsStr::new(&entry), &entry_path, true)?
    else {
        return Err(store_message(&path, "the cache entry is absent"));
    };
    for attempt in 0..=limit_seconds {
        #[cfg(unix)]
        {
            let file = match aiperf_core::fsio::artifact_file::create_new_file_at(
                &_entry,
                ".download.lock",
            ) {
                Ok(file) => Ok(file),
                Err(error) if io_error_kind(&error) == Some(std::io::ErrorKind::AlreadyExists) => {
                    aiperf_core::fsio::artifact_file::open_regular_file_at(
                        &_entry,
                        ".download.lock",
                    )
                }
                Err(error) => Err(error),
            }
            .map_err(|error| store_message(&path, error.to_string()))?;
            // SAFETY: the file is a live regular descriptor under retained
            // entry custody. flock never follows a path or retains raw pointers.
            let acquired = unsafe {
                libc::flock(
                    std::os::fd::AsRawFd::as_raw_fd(&file),
                    libc::LOCK_EX | libc::LOCK_NB,
                )
            } == 0;
            if acquired {
                return Ok(DownloadLock { file });
            }
        }
        #[cfg(not(unix))]
        {
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(_file) => return Ok(DownloadLock { path: path.clone() }),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(store_error(&path, error)),
            }
        }
        if attempt < limit_seconds {
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        }
    }
    Err(RemoteError::new(
        &path.display().to_string(),
        RemoteErrorKind::Transient,
        RemoteStage::Materialize,
        format!("{DOWNLOAD_LOCK_TIMEOUT_MESSAGE} after {limit_seconds} seconds"),
        "Retry after the other download finishes",
    ))
}

fn io_error_kind(error: &anyhow::Error) -> Option<std::io::ErrorKind> {
    error
        .downcast_ref::<std::io::Error>()
        .map(std::io::Error::kind)
}

/// Open the configured root without re-resolving any already-traversed parent.
#[cfg(unix)]
fn open_trusted_cache_root(
    cache: &CacheContext,
    create: bool,
) -> Result<Option<std::fs::File>, RemoteError> {
    let absolute = absolute_cache_root(cache)?;
    let mut components = absolute.components().peekable();
    if !matches!(components.next(), Some(std::path::Component::RootDir)) {
        return Err(unsafe_cache(&absolute, "the cache path is not absolute"));
    }
    let mut directory = aiperf_core::fsio::artifact_file::open_directory_no_follow(Path::new("/"))
        .map_err(|error| unsafe_cache(Path::new("/"), format!("opening it failed ({error})")))?;
    verify_cache_ancestor(&directory, Path::new("/"))?;
    let mut visited = PathBuf::from("/");
    while let Some(component) = components.next() {
        let std::path::Component::Normal(name) = component else {
            return Err(unsafe_cache(
                &absolute,
                "the cache path has an invalid component",
            ));
        };
        visited.push(name);
        let is_root = components.peek().is_none();
        directory = match aiperf_core::fsio::artifact_file::open_directory_at(&directory, name) {
            Ok(child) => child,
            Err(error) if io_error_kind(&error) == Some(std::io::ErrorKind::NotFound) => {
                if !create {
                    return Ok(None);
                }
                match aiperf_core::fsio::artifact_file::create_private_directory_at(
                    &directory,
                    &name.to_string_lossy(),
                ) {
                    Ok(child) => child,
                    Err(create_error)
                        if io_error_kind(&create_error)
                            == Some(std::io::ErrorKind::AlreadyExists) =>
                    {
                        aiperf_core::fsio::artifact_file::open_directory_at(&directory, name)
                            .map_err(|error| {
                                unsafe_cache(&visited, format!("opening it failed ({error})"))
                            })?
                    }
                    Err(error) => {
                        return Err(unsafe_cache(
                            &visited,
                            format!("creating it privately failed ({error})"),
                        ));
                    }
                }
            }
            Err(error) => {
                return Err(unsafe_cache(
                    &visited,
                    format!("opening it without following links failed ({error})"),
                ));
            }
        };
        if is_root {
            verify_cache_root_directory(&directory, &visited)?;
        } else {
            verify_cache_ancestor(&directory, &visited)?;
        }
    }
    if absolute == Path::new("/") {
        verify_cache_root_directory(&directory, &absolute)?;
    }
    Ok(Some(directory))
}

/// Windows has no Unix owner/mode authority check here. Retained relative
/// opens and final-entry shape/link checks still apply; ACL and reparse-point
/// isolation is explicitly outside this control.
#[cfg(not(unix))]
fn open_trusted_cache_root(
    cache: &CacheContext,
    create: bool,
) -> Result<Option<std::fs::File>, RemoteError> {
    let root = cache.root().to_owned();
    if create {
        std::fs::create_dir_all(&root).map_err(|error| store_error(&root, error))?;
    }
    match aiperf_core::fsio::artifact_file::open_directory_no_follow(&root) {
        Ok(directory) => Ok(Some(directory)),
        Err(_) if !create => Ok(None),
        Err(error) => Err(unsafe_cache(&root, format!("opening it failed ({error})"))),
    }
}

#[cfg(unix)]
fn absolute_cache_root(cache: &CacheContext) -> Result<PathBuf, RemoteError> {
    let root = cache.root().to_owned();
    let absolute = if root.is_absolute() {
        root
    } else {
        std::env::current_dir()
            .map_err(|error| store_error(&root, error))?
            .join(root)
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            std::path::Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            std::path::Component::RootDir => normalized.push(Path::new("/")),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    return Err(unsafe_cache(
                        &absolute,
                        "the cache path escapes the filesystem root",
                    ));
                }
            }
            std::path::Component::Normal(name) => normalized.push(name),
        }
    }
    Ok(normalized)
}

#[cfg(unix)]
fn verify_cache_ancestor(directory: &std::fs::File, path: &Path) -> Result<(), RemoteError> {
    use std::os::unix::fs::MetadataExt;
    let metadata = directory
        .metadata()
        .map_err(|error| unsafe_cache(path, format!("reading its metadata failed ({error})")))?;
    // SAFETY: `geteuid` takes no arguments and cannot fail.
    let effective_uid = unsafe { libc::geteuid() };
    if let Some(problem) = ancestor_trust_problem(metadata.mode(), metadata.uid(), effective_uid) {
        return Err(unsafe_cache(path, problem));
    }
    Ok(())
}

/// An ancestor is trusted when only the current user, root, or a sticky
/// root/user-owned directory's occupants can affect its entries. A sticky
/// foreign non-root owner is not sufficient: that owner can replace our child.
#[cfg(unix)]
fn ancestor_trust_problem(mode: u32, uid: u32, effective_uid: u32) -> Option<&'static str> {
    if uid != effective_uid && uid != 0 {
        return Some("an ancestor is owned by another non-root user");
    }
    if mode & 0o022 != 0 && mode & 0o1000 == 0 {
        return Some("an ancestor is group- or world-writable without the sticky bit");
    }
    None
}

#[cfg(unix)]
fn verify_cache_root_directory(directory: &std::fs::File, path: &Path) -> Result<(), RemoteError> {
    use std::os::unix::fs::MetadataExt;
    let metadata = directory
        .metadata()
        .map_err(|error| unsafe_cache(path, format!("reading its metadata failed ({error})")))?;
    // SAFETY: `geteuid` takes no arguments and cannot fail.
    let effective_uid = unsafe { libc::geteuid() };
    if let Some(problem) = root_trust_problem(metadata.mode(), metadata.uid(), effective_uid) {
        return Err(unsafe_cache(path, problem));
    }
    Ok(())
}

#[cfg(unix)]
fn root_trust_problem(mode: u32, uid: u32, effective_uid: u32) -> Option<&'static str> {
    if uid != effective_uid {
        return Some("it is not owned by the current user");
    }
    if mode & 0o022 != 0 {
        return Some("it is group- or world-writable");
    }
    None
}

#[cfg(unix)]
fn verify_cache_entry(directory: &std::fs::File) -> Result<(), &'static str> {
    use std::os::unix::fs::MetadataExt;
    let metadata = directory
        .metadata()
        .map_err(|_| "its metadata cannot be read")?;
    // SAFETY: `geteuid` takes no arguments and cannot fail.
    if metadata.uid() != unsafe { libc::geteuid() } {
        return Err("the cache entry is not owned by the current user");
    }
    if metadata.mode() & 0o022 != 0 {
        return Err("the cache entry is group- or world-writable");
    }
    Ok(())
}

#[cfg(not(unix))]
fn verify_cache_entry(directory: &std::fs::File) -> Result<(), &'static str> {
    directory
        .metadata()
        .map_err(|_| "its metadata cannot be read")?
        .is_dir()
        .then_some(())
        .ok_or("the cache entry is not a directory")
}

#[cfg(unix)]
fn unsafe_cache(path: &Path, reason: impl Into<String>) -> RemoteError {
    unsafe_cache_any(path, reason)
}

#[cfg(not(unix))]
fn unsafe_cache(path: &Path, reason: impl Into<String>) -> RemoteError {
    unsafe_cache_any(path, reason)
}

fn unsafe_cache_any(path: &Path, reason: impl Into<String>) -> RemoteError {
    RemoteError::new(
        &path.display().to_string(),
        RemoteErrorKind::UnsafePath,
        RemoteStage::Materialize,
        format!("the remote dataset cache is unsafe: {}", reason.into()),
        format!(
            "Set {REMOTE_CACHE_DIR_ENV} to a private directory owned by the current user, with no symbolic links or attacker-replaceable ancestors"
        ),
    )
}

fn cache_task_error(operation: &str, error: tokio::task::JoinError) -> RemoteError {
    RemoteError::new(
        "remote dataset cache",
        RemoteErrorKind::Transient,
        RemoteStage::Materialize,
        format!("{operation} failed ({error})"),
        "Retry",
    )
}

/// Digest an already-opened regular cache file without reopening its path.
fn digest_open_file(mut file: std::fs::File) -> std::io::Result<String> {
    use std::io::Read;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(hex_encode(&hasher.finalize()));
        }
        hasher.update(&buffer[..read]);
    }
}

fn store_message(path: &Path, message: impl Into<String>) -> RemoteError {
    RemoteError::new(
        &path.display().to_string(),
        RemoteErrorKind::Transient,
        RemoteStage::Materialize,
        message,
        format!("Check that {REMOTE_CACHE_DIR_ENV} names a writable private cache directory"),
    )
}

fn store_error(path: &Path, error: std::io::Error) -> RemoteError {
    RemoteError::new(
        &path.display().to_string(),
        RemoteErrorKind::Transient,
        RemoteStage::Materialize,
        format!("writing the cached download failed ({error})"),
        "Check that the dataset cache directory is writable",
    )
}

/// Cache root for remote-reference downloads.
///
/// `AIPERF_DATASET_REMOTE_CACHE_DIR` overrides it. The default is the user's
/// cache directory (`~/.cache/aiperf/remote`), not a path relative to wherever
/// the command happens to run: a CWD-relative cache silently scatters downloads
/// across every directory a run is launched from and writes into a source tree
/// during tests.
fn cache_root() -> PathBuf {
    if let Some(override_dir) =
        aiperf_core::env::read_raw_os(REMOTE_CACHE_DIR_ENV).filter(|value| !value.is_empty())
    {
        return override_dir.to_str().map_or_else(
            || PathBuf::from(&override_dir),
            aiperf_core::fsio::path::expand_home_tilde,
        );
    }
    home_directory()
        .map(|home| home.join(".cache").join("aiperf").join("remote"))
        .unwrap_or_else(|| PathBuf::from(".cache/aiperf/remote"))
}

/// The user's home directory, from the platform's conventional variable.
fn home_directory() -> Option<PathBuf> {
    #[cfg(windows)]
    const VARIABLE: &str = "USERPROFILE";
    #[cfg(not(windows))]
    const VARIABLE: &str = "HOME";
    aiperf_core::env::read_raw_os(VARIABLE)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Cache file name for a URL; never a name that could leave the cache entry.
///
/// The caller passes the URL it already parsed, so the resolve does not parse
/// the same reference twice. `None` is the parse-failure fallback and yields
/// the safe `download` name.
fn file_name_of(url: Option<&url::Url>) -> String {
    // The oracle takes the basename of the percent-DECODED path
    // (`PurePosixPath(unquote(urlsplit(url).path)).name`), so an encoded name
    // such as `chat%20data.jsonl` caches as `chat data.jsonl`, and an encoded
    // separator (`a%2Fb`) is a path boundary exactly as it is there.
    let path = url.map(|url| url.path().to_owned()).unwrap_or_default();
    let decoded = percent_encoding::percent_decode_str(&path)
        .decode_utf8_lossy()
        .into_owned();
    let name = decoded.rsplit('/').next().unwrap_or_default().to_owned();
    if name.is_empty() || name == "." || name == ".." || name.contains('\\') || name.contains('/') {
        return "download".to_owned();
    }
    // On Windows a `:` names an NTFS alternate data stream, and a drive prefix
    // resets the joined path out of the cache entry.
    if cfg!(windows) && name.contains(':') {
        return "download".to_owned();
    }
    name
}

fn hex_digest(bytes: &[u8]) -> String {
    hex_encode(&Sha256::digest(bytes))
}

/// Lowercase hex of `digest` in a single allocation.
///
/// `format!("{byte:02x}")` per byte allocates once per digest byte; a lookup
/// table writes both nibbles straight into the pre-sized string.
fn hex_encode(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        hex.push(HEX[(byte >> 4) as usize] as char);
        hex.push(HEX[(byte & 0x0f) as usize] as char);
    }
    hex
}

/// sha256 of a file on disk, streamed in bounded chunks.
async fn file_sha256(path: &Path, display: &str) -> Result<String, RemoteError> {
    use tokio::io::AsyncReadExt;

    let mut file = tokio::fs::File::open(path).await.map_err(|error| {
        RemoteError::new(
            display,
            RemoteErrorKind::Transient,
            RemoteStage::Materialize,
            format!("opening the downloaded file failed ({error})"),
            "Retry",
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).await.map_err(|error| {
            RemoteError::new(
                display,
                RemoteErrorKind::Transient,
                RemoteStage::Materialize,
                format!("reading the downloaded file failed ({error})"),
                "Retry",
            )
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::fetch::FetchOutcome;

    /// The injected Hub authority can carry URL credentials; the public
    /// diagnostic formatter must keep the authority readable without them.
    #[test]
    fn resolve_constraints_debug_redacts_endpoint_credentials() {
        let constraints = ResolveConstraints {
            hf_endpoint: Some(
                "https://canary-user:canary-password@mirror.invalid/hub?token=canary-query&page=2",
            ),
            ..ResolveConstraints::default()
        };
        let rendered = format!("{constraints:?}");
        for secret in ["canary-user", "canary-password", "canary-query"] {
            assert!(
                !rendered.contains(secret),
                "Debug leaked {secret}: {rendered}"
            );
        }
        assert!(
            rendered.contains("mirror.invalid/hub") && rendered.contains("page=2"),
            "the non-secret authority stays diagnosable: {rendered}"
        );
    }

    fn trusted_tempdir() -> tempfile::TempDir {
        #[cfg(unix)]
        {
            let root = std::env::var_os("AIPERF_TEST_TEMP_ROOT")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::path::PathBuf::from("/tmp"));
            let root = std::fs::canonicalize(root).unwrap();
            tempfile::tempdir_in(root).unwrap()
        }
        #[cfg(not(unix))]
        {
            tempfile::tempdir().unwrap()
        }
    }

    #[test]
    fn local_manifest_io_cannot_be_classified_as_a_network_failure() {
        for kind in [
            std::io::ErrorKind::ConnectionReset,
            std::io::ErrorKind::TimedOut,
        ] {
            let error = manifest_read_error(
                "hf://org/repo",
                &std::io::Error::new(kind, "local NFS manifest read failed"),
            );
            assert_eq!(error.kind, RemoteErrorKind::Transient);
            assert!(
                !error.is_network_failure(),
                "local {kind:?} must not defer to the pod: {error}"
            );
        }
    }

    #[test]
    fn remote_transport_provenance_survives_error_adapter_boundaries() {
        for error_type in [
            "TimeoutError",
            "ConnectError",
            "ClientConnectorError",
            "ClientConnectorDNSError",
            "ClientProxyConnectionError",
            "UnixClientConnectorError",
            "ServerDisconnectedError",
            "ClientOSError",
            "ConnectionReset",
        ] {
            let download = crate::dataset::error::DatasetError::Download(
                crate::dataset::error::DownloadError {
                    code: None,
                    error_type: error_type.to_owned(),
                    connection_failed: false,
                    message: "transport failed before a response".to_owned(),
                    cause: None,
                    context: None,
                },
            );
            assert!(
                http_error("https://bucket.test/data", download).is_network_failure(),
                "{error_type} must remain eligible for pod-side retry"
            );
        }
        for error_type in ["ProtocolError", "ClientConnectorCertificateError"] {
            let download = crate::dataset::error::DatasetError::Download(
                crate::dataset::error::DownloadError {
                    code: None,
                    error_type: error_type.to_owned(),
                    connection_failed: false,
                    message: "non-deferrable acquisition failure".to_owned(),
                    cause: None,
                    context: None,
                },
            );
            assert!(
                !http_error("https://bucket.test/data", download).is_network_failure(),
                "{error_type} must remain terminal on the submitter"
            );
        }

        let status = crate::dataset::error::DatasetError::HttpStatus {
            status: 503,
            message: "unavailable".to_owned(),
            error_code: None,
            error_type: "HttpError".to_owned(),
            public_message: None,
        };
        assert!(!http_error("https://bucket.test/data", status).is_network_failure());

        let s3_transport = s3_error(
            "s3://bucket/data",
            crate::dataset::remote::s3::S3Error::network("the S3 request timed out"),
            RemoteStage::Access,
        );
        assert!(s3_transport.is_network_failure());
        let s3_status = s3_error(
            "s3://bucket/data",
            crate::dataset::remote::s3::S3Error::new(
                RemoteErrorKind::Transient,
                "S3 returned HTTP 503",
            ),
            RemoteStage::Access,
        );
        assert!(!s3_status.is_network_failure());
    }

    #[derive(Default)]
    struct FakeS3 {
        calls: std::sync::Mutex<Vec<String>>,
        heads: std::sync::Mutex<
            std::collections::VecDeque<
                Result<
                    crate::dataset::remote::s3::S3ObjectMetadata,
                    crate::dataset::remote::s3::S3Error,
                >,
            >,
        >,
        gets: std::sync::Mutex<
            std::collections::VecDeque<
                Result<crate::dataset::remote::s3::S3Object, crate::dataset::remote::s3::S3Error>,
            >,
        >,
        lists: std::sync::Mutex<
            std::collections::VecDeque<
                Result<crate::dataset::remote::s3::S3ListPage, crate::dataset::remote::s3::S3Error>,
            >,
        >,
    }

    #[async_trait::async_trait]
    impl crate::dataset::remote::s3::S3Transport for FakeS3 {
        async fn head(
            &self,
            bucket: &str,
            key: &str,
            version_id: Option<&str>,
        ) -> Result<crate::dataset::remote::s3::S3ObjectMetadata, crate::dataset::remote::s3::S3Error>
        {
            self.calls
                .lock()
                .unwrap()
                .push(format!("HEAD {bucket}/{key} version={version_id:?}"));
            self.heads.lock().unwrap().pop_front().expect("mock head")
        }

        async fn get(
            &self,
            bucket: &str,
            key: &str,
            version_id: Option<&str>,
            if_match: Option<&str>,
            range: Option<(u64, u64)>,
        ) -> Result<crate::dataset::remote::s3::S3Object, crate::dataset::remote::s3::S3Error>
        {
            self.calls.lock().unwrap().push(format!(
                "GET {bucket}/{key} version={version_id:?} if_match={if_match:?} range={range:?}"
            ));
            self.gets.lock().unwrap().pop_front().expect("mock get")
        }

        async fn list(
            &self,
            bucket: &str,
            prefix: &str,
            continuation: Option<&str>,
        ) -> Result<crate::dataset::remote::s3::S3ListPage, crate::dataset::remote::s3::S3Error>
        {
            self.calls.lock().unwrap().push(format!(
                "LIST {bucket}/{prefix} continuation={continuation:?}"
            ));
            self.lists.lock().unwrap().pop_front().expect("mock list")
        }
    }

    fn s3_bytes(bytes: impl Into<Bytes>) -> crate::dataset::remote::s3::S3Object {
        crate::dataset::remote::s3::S3Object {
            bytes: bytes.into(),
        }
    }

    fn s3_not_found() -> crate::dataset::remote::s3::S3Error {
        crate::dataset::remote::s3::S3Error::missing_object("not found")
    }

    fn s3_listing(keys: &[(&str, &str)]) -> crate::dataset::remote::s3::S3ListPage {
        crate::dataset::remote::s3::S3ListPage {
            objects: keys
                .iter()
                .map(|(key, etag)| crate::dataset::remote::s3::S3ListedObject {
                    key: (*key).to_owned(),
                    etag: Some((*etag).to_owned()),
                })
                .collect(),
            next_token: None,
        }
    }

    /// The cache name of a URL, parsed the way `resolve_http` parses it.
    fn name_of(url: &str) -> String {
        file_name_of(url::Url::parse(url).ok().as_ref())
    }

    #[test]
    fn cache_file_names_never_escape_the_entry_directory() {
        assert_eq!(
            name_of("https://example.com/a/chat.jsonl.gz"),
            "chat.jsonl.gz"
        );
        assert_eq!(name_of("https://example.com/"), "download");
        assert_eq!(name_of("https://example.com/a/.."), "download");
    }

    /// The oracle caches the percent-DECODED basename, so the loader sees the
    /// same name the server published.
    #[test]
    fn cache_file_names_are_percent_decoded_like_the_oracle() {
        assert_eq!(
            name_of("https://example.com/a/chat%20data.jsonl"),
            "chat data.jsonl"
        );
        // An encoded separator is a path boundary after decoding, exactly as
        // `PurePosixPath(unquote(path)).name` treats it.
        assert_eq!(name_of("https://example.com/a%2Fb.parquet"), "b.parquet");
    }

    /// An unparseable reference uses the safe `download` fallback name.
    #[test]
    fn an_unparseable_url_falls_back_to_the_download_name() {
        assert_eq!(file_name_of(None), "download");
    }

    /// The content digest must not displace the extension: the loader
    /// dispatches on it, so `trace.parquet` has to stay a `.parquet` file.
    #[test]
    fn the_cached_name_keeps_the_extension_last() {
        assert_eq!(
            cached_file_name("trace.parquet", "abc123"),
            "trace.abc123.parquet"
        );
        assert_eq!(
            cached_file_name("chat.jsonl.gz", "abc123"),
            "chat.jsonl.abc123.gz"
        );
        assert_eq!(cached_file_name("download", "abc123"), "download.abc123");
        assert_eq!(cached_file_name(".netrc", "abc123"), ".netrc.abc123");
        assert_eq!(
            cached_file_name("folder/trace.parquet", "abc123"),
            "folder/trace.abc123.parquet"
        );
    }

    /// A 200 HTML page (an SPA catch-all or SSO landing page) is not a
    /// manifest; the oracle skips it by Content-Type, and the byte-level
    /// approximation must not mistake a JSON manifest for one.
    #[test]
    fn html_sidecar_bodies_are_not_manifests() {
        assert!(looks_like_html(b"<!doctype html><html></html>"));
        assert!(looks_like_html(b"  \n\t<html>"));
        assert!(!looks_like_html(br#"{"aiperf_manifest_version":1}"#));
        assert!(!looks_like_html(b""));
    }

    #[test]
    fn an_s3_prefix_pin_uses_the_selected_object_key() {
        let reference = RemoteRef::parse("s3://my-traces/chat/").unwrap();
        assert_eq!(
            s3_pinned_ref(&reference, Some("v:v1"), Some("chat/data.parquet")),
            "s3://my-traces/chat/data.parquet?versionId=v1"
        );
    }

    #[test]
    fn a_manifest_and_an_authored_format_must_agree() {
        let manifest = Manifest::parse(
            br#"{"aiperf_manifest_version":1,"format":"mooncake_trace"}"#,
            ManifestKind::Sidecar,
            "https://example.com/t.jsonl",
        )
        .unwrap();
        let error = reconcile_format(
            "https://example.com/t.jsonl",
            Some("single_turn"),
            Some(&manifest),
        )
        .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::Incompatible);
        assert!(
            error.what.contains("declares format 'mooncake_trace'"),
            "{error}"
        );
    }

    #[test]
    fn format_aliases_reconcile_to_the_same_cache_identity() {
        let manifest = Manifest::parse(
            br#"{"aiperf_manifest_version":1,"format":"h_cua_perf"}"#,
            ManifestKind::Sidecar,
            "https://example.com/t.jsonl",
        )
        .unwrap();
        for authored in ["h_cua_perf", "H_CUA_PERF", "h-cua-perf"] {
            assert_eq!(
                reconcile_format(
                    "https://example.com/t.jsonl",
                    Some(authored),
                    Some(&manifest)
                )
                .unwrap(),
                Some("h_cua_perf".to_owned())
            );
        }
    }

    #[test]
    fn a_manifest_format_is_used_when_no_format_is_authored() {
        let manifest = Manifest::parse(
            br#"{"aiperf_manifest_version":1,"format":"mooncake_trace"}"#,
            ManifestKind::Sidecar,
            "https://example.com/t.jsonl",
        )
        .unwrap();
        assert_eq!(
            reconcile_format("https://example.com/t.jsonl", None, Some(&manifest)).unwrap(),
            Some("mooncake_trace".to_owned())
        );
    }

    #[test]
    fn a_declared_digest_mismatch_names_both_digests() {
        let manifest = Manifest::parse(
            format!(
                r#"{{"aiperf_manifest_version":1,"format":"x","sha256":"{}"}}"#,
                "b".repeat(64)
            )
            .as_bytes(),
            ManifestKind::Sidecar,
            "https://example.com/t.jsonl",
        )
        .unwrap();
        let error = verify_declared_digest(
            "https://example.com/t.jsonl",
            Some(&manifest),
            &"a".repeat(64),
            false,
        )
        .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::ChecksumMismatch);
        assert!(error.what.contains(&"b".repeat(64)), "{error}");
    }

    #[test]
    fn a_matching_declared_digest_is_accepted() {
        let digest = "a".repeat(64);
        let manifest = Manifest::parse(
            format!(r#"{{"aiperf_manifest_version":1,"format":"x","sha256":"{digest}"}}"#)
                .as_bytes(),
            ManifestKind::Sidecar,
            "https://example.com/t.jsonl",
        )
        .unwrap();
        verify_declared_digest(
            "https://example.com/t.jsonl",
            Some(&manifest),
            &digest,
            false,
        )
        .unwrap();
    }

    #[test]
    fn unsigned_http_envelope_parameters_do_not_alias_offline_entries() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let temporary = trusted_tempdir();
        let cache = CacheContext::new(Some(temporary.path()));
        let cases = [
            (
                "https://example.com/t.jsonl?expires=one&sv=a",
                "first-object",
            ),
            (
                "https://example.com/t.jsonl?expires=two&sv=b",
                "second-object",
            ),
        ];
        for (url, text) in &cases {
            let reference = RemoteRef::parse(url).unwrap();
            let key = reference.canonical();
            let bytes = text.as_bytes();
            let entry = CacheEntry {
                canonical: None,
                object_key: None,
                data: CachedFile {
                    sha256: hex_digest(bytes),
                    size_bytes: bytes.len() as u64,
                    validator: None,
                },
                sidecar: None,
                pinned_ref: None,
                resolved_version: None,
                format: Some("mooncake_trace".to_owned()),
                root_manifest: false,
                directory: None,
            };
            runtime
                .block_on(write_cache_entry(&cache, &key, &entry))
                .unwrap();
            let path = data_path(&cache, &key, "t.jsonl", &entry.data.sha256);
            runtime
                .block_on(write_atomically(&cache, &path, bytes))
                .unwrap();
        }
        for (url, expected) in &cases {
            let reference = RemoteRef::parse(url).unwrap();
            let resolved = runtime
                .block_on(resolve_http_offline(
                    &cache,
                    &reference,
                    None,
                    ResolveConstraints::default(),
                ))
                .unwrap();
            assert_eq!(
                std::fs::read_to_string(resolved.local_path).unwrap(),
                *expected
            );
        }
    }

    #[test]
    fn an_s3_prefix_rejects_a_version_id_before_transport() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let error = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat/?versionId=v1").unwrap(),
                None,
                &FakeS3::default(),
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
        assert!(error.what.contains("prefix"), "{error}");
    }

    #[test]
    fn an_s3_object_downloads_its_pinned_version() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::an_s3_object_downloads_its_pinned_version"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its process.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"etag\"".to_owned()),
                version_id: Some("v1".to_owned()),
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"data"))));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let resolved = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat.jsonl?versionId=v1").unwrap(),
                Some("mooncake_trace"),
                &transport,
            ))
            .unwrap();
        assert_eq!(std::fs::read(resolved.local_path).unwrap(), b"data");
        assert!(resolved.pinned_ref.ends_with("?versionId=v1"));
        assert!(!resolved.data_is_dir);

        // SAFETY: the isolated child performs no further network resolution.
        unsafe { std::env::set_var(REMOTE_OFFLINE_ENV, "1") };
        let offline = runtime
            .block_on(resolve_input_file_with_constraints(
                "s3://my-traces/chat.jsonl?versionId=v1",
                Some("mooncake_trace"),
                ResolveConstraints {
                    expected_version: Some(&resolved.resolved_version),
                    ..ResolveConstraints::default()
                },
            ))
            .unwrap();
        assert_eq!(std::fs::read(offline.local_path).unwrap(), b"data");
    }

    #[test]
    fn a_maximum_length_s3_file_name_round_trips_through_the_cache() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_maximum_length_s3_file_name_round_trips_through_the_cache"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its process.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"etag\"".to_owned()),
                version_id: Some("v1".to_owned()),
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"data"))));
        let name = format!("{}.{}", "a".repeat(200), "b".repeat(54));
        assert_eq!(name.len(), 255);
        let reference = format!("s3://my-traces/{name}?versionId=v1");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let resolved = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse(&reference).unwrap(),
                Some("mooncake_trace"),
                &transport,
            ))
            .unwrap();
        assert_eq!(std::fs::read(&resolved.local_path).unwrap(), b"data");
        assert!(
            resolved
                .local_path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(&format!(".{}", "b".repeat(54)))
        );

        // SAFETY: the isolated child performs no further network resolution.
        unsafe { std::env::set_var(REMOTE_OFFLINE_ENV, "1") };
        let offline = runtime
            .block_on(resolve_input_file(&reference, Some("mooncake_trace")))
            .unwrap();
        assert_eq!(std::fs::read(offline.local_path).unwrap(), b"data");
    }

    #[test]
    fn an_s3_prefix_materializes_the_same_listing_it_pins() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::an_s3_prefix_materializes_the_same_listing_it_pins"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its process.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let transport = FakeS3::default();
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(
                br#"{"aiperf_manifest_version":1,"format":"mooncake_trace","path":"data"}"#,
            ))));
        transport
            .heads
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        let page = s3_listing(&[
            ("chat/data/", ""),
            ("chat/data/a.parquet", "\"a\""),
            ("chat/data/b.parquet", "\"b\""),
        ]);
        transport.lists.lock().unwrap().push_back(Ok(page.clone()));
        transport.lists.lock().unwrap().push_back(Ok(page.clone()));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"first"))));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"second"))));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let resolved = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat/").unwrap(),
                None,
                &transport,
            ))
            .unwrap();
        assert!(resolved.data_is_dir);
        assert!(resolved.pinned_ref.contains("list%3A"));
        let names: Vec<String> = std::fs::read_dir(&resolved.local_path)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names.len(), 2);
        assert!(names.iter().any(|name| name.starts_with("a.")));
        assert!(names.iter().any(|name| name.starts_with("b.")));
        assert_eq!(
            transport.calls.lock().unwrap().as_slice(),
            [
                "GET my-traces/chat/aiperf.json version=None if_match=None range=None",
                "HEAD my-traces/chat/data version=None",
                "LIST my-traces/chat/data/ continuation=None",
                "LIST my-traces/chat/data/ continuation=None",
                "GET my-traces/chat/data/a.parquet version=None if_match=Some(\"\\\"a\\\"\") range=None",
                "GET my-traces/chat/data/b.parquet version=None if_match=Some(\"\\\"b\\\"\") range=None",
            ]
        );

        // Re-resolving the emitted list pin authenticates it against the origin
        // listing and then serves the already verified directory from cache.
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(
                br#"{"aiperf_manifest_version":1,"format":"mooncake_trace","path":"data"}"#,
            ))));
        transport
            .heads
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        transport.lists.lock().unwrap().push_back(Ok(page));
        let authored_pin = RemoteRef::parse(&resolved.pinned_ref).unwrap();
        let warm = runtime
            .block_on(resolve_s3_with_transport(&authored_pin, None, &transport))
            .unwrap();
        assert_eq!(warm.pinned_ref, resolved.pinned_ref);

        // SAFETY: the isolated child performs no further network resolution.
        unsafe { std::env::set_var(REMOTE_OFFLINE_ENV, "1") };
        let offline = runtime
            .block_on(resolve_input_file_with_constraints(
                &resolved.pinned_ref,
                None,
                ResolveConstraints {
                    expected_version: Some(&resolved.resolved_version),
                    ..ResolveConstraints::default()
                },
            ))
            .unwrap();
        assert_eq!(std::fs::read_dir(offline.local_path).unwrap().count(), 2);
    }

    #[test]
    fn selected_s3_object_pin_and_request_identity_survive_fresh_warm_and_offline() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::selected_s3_object_pin_and_request_identity_survive_fresh_warm_and_offline"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let transport = FakeS3::default();
        for _ in 0..2 {
            transport.heads.lock().unwrap().push_back(Ok(
                crate::dataset::remote::s3::S3ObjectMetadata {
                    etag: Some("\"etag\"".to_owned()),
                    version_id: Some("v1".to_owned()),
                },
            ));
        }
        // Fresh: optional sidecar miss, then data. Warm: sidecar miss only.
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"data"))));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        let reference = RemoteRef::parse("s3://my-traces/chat.jsonl").unwrap();
        let fresh = runtime
            .block_on(resolve_s3_with_transport(
                &reference,
                Some("mooncake_trace"),
                &transport,
            ))
            .unwrap_or_else(|error| {
                panic!(
                    "fresh S3 resolve failed: {error:?}; calls={:?}",
                    transport.calls.lock().unwrap()
                )
            });
        assert_eq!(fresh.pinned_ref, "s3://my-traces/chat.jsonl?versionId=v1");
        assert_eq!(fresh.resolved_version, "v:v1");
        assert_eq!(
            transport.calls.lock().unwrap().as_slice(),
            [
                "HEAD my-traces/chat.jsonl version=None",
                "GET my-traces/chat.jsonl.aiperf.json version=None if_match=None range=None",
                "GET my-traces/chat.jsonl version=Some(\"v1\") if_match=None range=None",
            ]
        );

        // The warm pass still performs origin metadata checks but no data GET.
        let warm = runtime
            .block_on(resolve_s3_with_transport(
                &reference,
                Some("mooncake_trace"),
                &transport,
            ))
            .unwrap();
        assert_eq!(warm.pinned_ref, fresh.pinned_ref);
        assert_eq!(transport.calls.lock().unwrap().len(), 5);
        // SAFETY: the isolated child performs no further origin access.
        unsafe { std::env::set_var(REMOTE_OFFLINE_ENV, "1") };
        let offline = runtime
            .block_on(resolve_input_file(
                &fresh.pinned_ref,
                Some("mooncake_trace"),
            ))
            .unwrap();
        assert_eq!(offline.pinned_ref, fresh.pinned_ref);
        assert_eq!(transport.calls.lock().unwrap().len(), 5);
    }

    #[cfg(unix)]
    #[test]
    fn a_hardlinked_latest_pointer_fails_offline_without_origin_access() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_hardlinked_latest_pointer_fails_offline_without_origin_access"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, &root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"etag\"".to_owned()),
                version_id: Some("v1".to_owned()),
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"data"))));
        let reference = RemoteRef::parse("s3://my-traces/chat.jsonl").unwrap();
        runtime
            .block_on(resolve_s3_with_transport(
                &reference,
                Some("mooncake_trace"),
                &transport,
            ))
            .unwrap();
        let cache = CacheContext::new(None);
        let latest = entry_directory(&cache, &reference.canonical()).join("latest.json");
        std::fs::hard_link(&latest, root.join("planted-latest")).unwrap();
        let calls = transport.calls.lock().unwrap().len();
        // SAFETY: the isolated child performs no further origin access.
        unsafe { std::env::set_var(REMOTE_OFFLINE_ENV, "1") };
        let error = runtime
            .block_on(resolve_input_file(
                "s3://my-traces/chat.jsonl",
                Some("mooncake_trace"),
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
        assert_eq!(transport.calls.lock().unwrap().len(), calls);
    }

    #[test]
    fn s3_absence_and_required_manifest_taxonomy_do_not_use_public_not_found() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::s3_absence_and_required_manifest_taxonomy_do_not_use_public_not_found"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();

        let unknown_head = FakeS3::default();
        unknown_head.heads.lock().unwrap().push_back(Err(
            crate::dataset::remote::s3::S3Error::new(RemoteErrorKind::NotFound, "HTTP 400"),
        ));
        let error = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat.jsonl").unwrap(),
                None,
                &unknown_head,
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
        assert_eq!(unknown_head.calls.lock().unwrap().len(), 1);
        assert!(unknown_head.gets.lock().unwrap().is_empty());
        assert!(unknown_head.lists.lock().unwrap().is_empty());

        let unknown_sidecar = FakeS3::default();
        unknown_sidecar.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"etag\"".to_owned()),
                version_id: Some("v1".to_owned()),
            },
        ));
        unknown_sidecar.gets.lock().unwrap().push_back(Err(
            crate::dataset::remote::s3::S3Error::new(RemoteErrorKind::NotFound, "HTTP 400"),
        ));
        let error = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat.jsonl").unwrap(),
                None,
                &unknown_sidecar,
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
        assert_eq!(unknown_sidecar.calls.lock().unwrap().len(), 2);
        assert!(unknown_sidecar.lists.lock().unwrap().is_empty());

        let missing_root = FakeS3::default();
        missing_root
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        let error = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat/").unwrap(),
                None,
                &missing_root,
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::ManifestInvalid);
        assert_eq!(
            missing_root.calls.lock().unwrap().as_slice(),
            ["GET my-traces/chat/aiperf.json version=None if_match=None range=None"]
        );
        assert!(missing_root.heads.lock().unwrap().is_empty());
        assert!(missing_root.lists.lock().unwrap().is_empty());

        let marker_only = FakeS3::default();
        marker_only
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(
                br#"{"aiperf_manifest_version":1,"format":"mooncake_trace","path":"data"}"#,
            ))));
        marker_only
            .heads
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        let page = s3_listing(&[("chat/data/", "")]);
        marker_only
            .lists
            .lock()
            .unwrap()
            .push_back(Ok(page.clone()));
        marker_only.lists.lock().unwrap().push_back(Ok(page));
        let error = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat/").unwrap(),
                None,
                &marker_only,
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::ManifestInvalid);
        assert_eq!(marker_only.gets.lock().unwrap().len(), 0);
        assert_eq!(marker_only.lists.lock().unwrap().len(), 0);
    }

    #[test]
    fn an_s3_listing_change_refuses_before_any_data_download() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::an_s3_listing_change_refuses_before_any_data_download"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its process.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let transport = FakeS3::default();
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(
                br#"{"aiperf_manifest_version":1,"format":"mooncake_trace","path":"data"}"#,
            ))));
        transport
            .heads
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        transport
            .lists
            .lock()
            .unwrap()
            .push_back(Ok(s3_listing(&[("chat/data/a.parquet", "\"a\"")])));
        transport
            .lists
            .lock()
            .unwrap()
            .push_back(Ok(s3_listing(&[("chat/data/b.parquet", "\"b\"")])));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let error = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat/").unwrap(),
                None,
                &transport,
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
        assert!(error.what.contains("listing changed"), "{error}");
        assert!(transport.gets.lock().unwrap().is_empty());
    }

    #[test]
    fn access_stage_s3_version_pins_fail_before_data_download() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::access_stage_s3_version_pins_fail_before_data_download"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its process.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();

        let object = FakeS3::default();
        object
            .heads
            .lock()
            .unwrap()
            .push_back(Ok(crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"v2\"".to_owned()),
                version_id: None,
            }));
        object.gets.lock().unwrap().push_back(Err(s3_not_found()));
        let error = runtime
            .block_on(resolve_s3_with_transport_and_constraints(
                &CacheContext::new(None),
                &RemoteRef::parse("s3://my-traces/chat.jsonl").unwrap(),
                Some("mooncake_trace"),
                &object,
                ResolveConstraints {
                    expected_version: Some("etag:\"v1\""),
                    ..ResolveConstraints::default()
                },
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
        assert!(error.what.contains("changed after its version was pinned"));
        assert!(object.gets.lock().unwrap().is_empty());

        let authored_object = FakeS3::default();
        authored_object.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"v2\"".to_owned()),
                version_id: None,
            },
        ));
        let error = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat.jsonl#etag%3A%22v1%22").unwrap(),
                Some("mooncake_trace"),
                &authored_object,
            ))
            .unwrap_err();
        assert!(error.what.contains("changed after its version was pinned"));
        assert!(authored_object.gets.lock().unwrap().is_empty());

        authored_object.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"v1\"".to_owned()),
                version_id: None,
            },
        ));
        authored_object
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        authored_object
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"data"))));
        let resolved = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat.jsonl#etag%3A%22v1%22").unwrap(),
                Some("mooncake_trace"),
                &authored_object,
            ))
            .unwrap();
        assert_eq!(resolved.resolved_version, "etag:\"v1\"");
        assert_eq!(
            resolved.pinned_ref,
            "s3://my-traces/chat.jsonl#etag%3A%22v1%22"
        );

        let prefix = FakeS3::default();
        prefix
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(
                br#"{"aiperf_manifest_version":1,"format":"mooncake_trace","path":"data"}"#,
            ))));
        prefix.heads.lock().unwrap().push_back(Err(s3_not_found()));
        prefix
            .lists
            .lock()
            .unwrap()
            .push_back(Ok(s3_listing(&[("chat/data/a.parquet", "\"a\"")])));
        let error = runtime
            .block_on(resolve_s3_with_transport_and_constraints(
                &CacheContext::new(None),
                &RemoteRef::parse("s3://my-traces/chat/").unwrap(),
                None,
                &prefix,
                ResolveConstraints {
                    expected_version: Some(concat!("list:", "00000000000000000000000000000000")),
                    ..ResolveConstraints::default()
                },
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
        assert!(error.what.contains("changed after its version was pinned"));
        assert!(prefix.gets.lock().unwrap().is_empty());
        assert!(prefix.lists.lock().unwrap().is_empty());
    }

    /// A manifest read is refused as soon as it passes the ceiling instead of
    /// being read to the end, and a manifest at the ceiling is returned whole.
    #[test]
    fn a_manifest_read_stops_at_the_size_ceiling() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let directory = std::env::temp_dir().join(format!(
            "aiperf-remote-read-bounded-{}-{}",
            std::process::id(),
            unique_suffix()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("aiperf.json");
        let ceiling = crate::dataset::remote::manifest::MAX_MANIFEST_BYTES;

        std::fs::write(&path, vec![b'{'; ceiling + 1]).unwrap();
        let error = runtime
            .block_on(read_bounded(&path, "https://example.com/aiperf.json"))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::ManifestInvalid);
        assert!(error.what.contains("larger than 1 MiB"), "{error}");

        std::fs::write(&path, vec![b'{'; ceiling]).unwrap();
        let bytes = runtime
            .block_on(read_bounded(&path, "https://example.com/aiperf.json"))
            .unwrap();
        assert_eq!(bytes.len(), ceiling);

        let _ = std::fs::remove_dir_all(&directory);
    }

    /// The metadata a warm run reads back is exactly what the previous run
    /// wrote: the data digest, its validator, and the sidecar's.
    #[test]
    fn hf_structured_error_codes_own_revision_and_gated_taxonomy() {
        for (code, expected) in [
            ("RevisionNotFound", RemoteErrorKind::RevisionNotFound),
            ("GatedRepo", RemoteErrorKind::Gated),
        ] {
            let error = hf_metadata_error(
                "hf://datasets/org/repo",
                crate::dataset::error::DatasetError::HttpStatus {
                    status: 403,
                    message: "revision text is not the authority".to_owned(),
                    error_code: Some(code.to_owned()),
                    error_type: "HubError".to_owned(),
                    public_message: None,
                },
            );
            assert_eq!(error.kind, expected);
        }
        let error = hf_metadata_error(
            "hf://datasets/org/repo",
            crate::dataset::error::DatasetError::HttpStatus {
                status: 404,
                message: "RevisionNotFound in a body is only text".to_owned(),
                error_code: None,
                error_type: "NotFound".to_owned(),
                public_message: None,
            },
        );
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
    }

    #[test]
    fn connection_failure_is_typed_separately_from_other_transients() {
        for error_type in [
            "ConnectError",
            "ClientConnectorDNSError",
            "ClientConnectorError",
        ] {
            let download = || {
                crate::dataset::error::DatasetError::Download(
                    crate::dataset::error::DownloadError {
                        code: None,
                        error_type: error_type.to_owned(),
                        connection_failed: true,
                        message: "connection refused".to_owned(),
                        cause: None,
                        context: None,
                    },
                )
            };
            for error in [
                hf_metadata_error("hf://datasets/org/repo", download()),
                http_error("https://example.com/data.jsonl", download()),
            ] {
                assert_eq!(error.kind, RemoteErrorKind::ConnectionFailed);
                assert_eq!(error.kind.as_str(), "connection_failed");
                assert!(error.kind.is_retryable());
                assert_eq!(
                    error.origin,
                    super::super::error::RemoteErrorOrigin::Network
                );
                assert!(
                    error.is_network_failure(),
                    "{error_type} must defer: {error}"
                );
            }
        }
        assert!(RemoteErrorKind::Transient.is_retryable());
    }

    #[test]
    fn timeout_and_disconnect_adapters_defer_only_without_a_response_code() {
        for error_type in [
            "TimeoutError",
            "ServerDisconnectedError",
            "ClientOSError",
            "ConnectionReset",
        ] {
            for code in [None, Some(429), Some(503)] {
                let download = || {
                    crate::dataset::error::DatasetError::Download(
                        crate::dataset::error::DownloadError {
                            code,
                            error_type: error_type.to_owned(),
                            connection_failed: false,
                            message: "typed transport failure, not a manifest error".to_owned(),
                            cause: None,
                            context: None,
                        },
                    )
                };
                for error in [
                    hf_metadata_error("hf://org/repo", download()),
                    http_error("https://example.com/data", download()),
                ] {
                    assert_eq!(
                        error.is_network_failure(),
                        code.is_none(),
                        "{error_type}/{code:?}: {error}"
                    );
                    if code.is_none() {
                        assert_eq!(error.kind, RemoteErrorKind::Transient);
                        assert_eq!(
                            error.origin,
                            super::super::error::RemoteErrorOrigin::Network
                        );
                    } else {
                        assert_eq!(error.origin, super::super::error::RemoteErrorOrigin::Local);
                    }
                }
            }
        }
        let manifest = hf_metadata_error(
            "hf://org/repo",
            crate::dataset::error::DatasetError::Validation("invalid Hub metadata".into()),
        );
        assert_eq!(manifest.kind, RemoteErrorKind::ManifestInvalid);
        assert_eq!(
            manifest.origin,
            super::super::error::RemoteErrorOrigin::Local
        );
        assert!(!manifest.is_network_failure());
    }

    #[test]
    fn network_deferral_adapters_keep_tls_protocol_status_and_local_errors_terminal() {
        for error_type in [
            "ProtocolError",
            "ClientConnectorCertificateError",
            "ClientConnectorSSLError",
            "SSLError",
            "RedirectError",
            "UnknownTransportError",
        ] {
            for connection_failed in [false, true] {
                let download = || {
                    crate::dataset::error::DatasetError::Download(
                        crate::dataset::error::DownloadError {
                            code: None,
                            error_type: error_type.to_owned(),
                            connection_failed,
                            message: "terminal transport condition".to_owned(),
                            cause: None,
                            context: None,
                        },
                    )
                };
                for error in [
                    http_error("https://example.com/data", download()),
                    hf_metadata_error("hf://org/repo", download()),
                ] {
                    assert!(!error.is_network_failure(), "{error_type}: {error}");
                }
            }
        }
        for status in [302, 307, 403, 404, 429, 500, 503] {
            let coded_download = || {
                crate::dataset::error::DatasetError::Download(
                    crate::dataset::error::DownloadError {
                        code: Some(status),
                        error_type: "ConnectError".to_owned(),
                        connection_failed: true,
                        message: "a response code must not become network provenance".to_owned(),
                        cause: None,
                        context: None,
                    },
                )
            };
            let response = || crate::dataset::error::DatasetError::HttpStatus {
                status,
                message: "origin response".to_owned(),
                error_code: None,
                error_type: "HttpError".to_owned(),
                public_message: None,
            };
            for error in [
                http_error("https://example.com/data", coded_download()),
                hf_metadata_error("hf://org/repo", coded_download()),
                http_error("https://example.com/data", response()),
                hf_metadata_error("hf://org/repo", response()),
            ] {
                assert!(!error.is_network_failure(), "HTTP {status}: {error}");
            }
        }
        for error in [
            http_error(
                "https://example.com/data",
                crate::dataset::error::DatasetError::Transient("local cache I/O failed".into()),
            ),
            hf_metadata_error(
                "hf://org/repo",
                crate::dataset::error::DatasetError::Transient("local metadata I/O failed".into()),
            ),
        ] {
            assert!(
                !error.is_network_failure(),
                "local transient must not defer: {error}"
            );
        }
    }

    #[test]
    fn refused_loopback_connect_preserves_deferrable_provenance_through_both_adapters() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::refused_loopback_connect_preserves_deferrable_provenance_through_both_adapters"
            ),
            &[
                ("AIPERF_DATASET_ACCEPT_ENCODING", None),
                ("AIPERF_DATASET_REMOTE_CONNECT_TIMEOUT", None),
                ("AIPERF_DATASET_REMOTE_READ_TIMEOUT", None),
                ("HTTP_PROXY", None),
                ("http_proxy", None),
                ("HTTPS_PROXY", None),
                ("https_proxy", None),
                ("ALL_PROXY", None),
                ("all_proxy", None),
                ("NO_PROXY", Some("127.0.0.1,localhost")),
                ("no_proxy", Some("127.0.0.1,localhost")),
            ],
        ) {
            return;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            // Binding without listening reserves the port but refuses connects;
            // keeping the socket alive avoids the bind/drop/reuse race.
            let reserved = tokio::net::TcpSocket::new_v4().unwrap();
            reserved
                .bind((std::net::Ipv4Addr::LOCALHOST, 0).into())
                .unwrap();
            let url = format!("http://{}/data.jsonl", reserved.local_addr().unwrap());
            let cache = tempfile::tempdir().unwrap();
            let fetcher = HttpDatasetFetcher::new(cache.path()).with_trust_env(false);
            for is_hf in [false, true] {
                let download = fetcher
                    .fetch_uncached(&url, None, Some(1024))
                    .await
                    .unwrap_err();
                let crate::dataset::error::DatasetError::Download(details) = &download else {
                    panic!("expected a transport download failure: {download}");
                };
                assert!(details.connection_failed, "{details:?}");
                assert!(details.code.is_none());
                let error = if is_hf {
                    hf_metadata_error("hf://org/repo/data.jsonl", download)
                } else {
                    http_error(&url, download)
                };
                assert_eq!(error.kind, RemoteErrorKind::ConnectionFailed);
                assert_eq!(
                    error.origin,
                    super::super::error::RemoteErrorOrigin::Network
                );
                assert!(error.is_network_failure(), "{error}");
            }
            drop(reserved);
        });
    }

    #[test]
    fn hf_metadata_401_distinguishes_present_and_absent_credentials() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::hf_metadata_401_distinguishes_present_and_absent_credentials"
            ),
            // An ambient token file outranks the `HF_HOME` this test sets, so
            // the child starts with every credential source cleared and the
            // test's own assignments are the only ones in play.
            &[
                ("HF_TOKEN_PATH", None),
                ("HF_TOKEN", None),
                ("HUGGING_FACE_HUB_TOKEN", None),
                ("HF_HOME", None),
            ],
        ) {
            return;
        }
        let make_error = || crate::dataset::error::DatasetError::HttpStatus {
            status: 401,
            message: "unauthorized".to_owned(),
            error_code: None,
            error_type: "Unauthorized".to_owned(),
            public_message: None,
        };
        let home = trusted_tempdir();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe {
            std::env::set_var("HF_HOME", home.path());
            std::env::set_var("HF_TOKEN", "present");
        }
        assert_eq!(
            hf_metadata_error("hf://datasets/org/repo", make_error()).kind,
            RemoteErrorKind::AuthDenied
        );
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe {
            std::env::remove_var("HF_TOKEN");
            std::env::remove_var("HUGGING_FACE_HUB_TOKEN");
        }
        assert_eq!(
            hf_metadata_error("hf://datasets/org/repo", make_error()).kind,
            RemoteErrorKind::AuthMissing
        );
    }

    #[test]
    fn cache_root_expands_only_home_tilde_forms() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::cache_root_expands_only_home_tilde_forms"),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let home = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe {
            std::env::set_var("HOME", &home);
            std::env::set_var(REMOTE_CACHE_DIR_ENV, "~/nested/cache");
        }
        assert_eq!(cache_root(), home.join("nested/cache"));
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, "~user/cache") };
        assert_eq!(cache_root(), PathBuf::from("~user/cache"));
    }

    #[test]
    fn http_version_pins_accept_only_http_equivalent_validators() {
        verify_http_version_pin(
            "https://example.com/t",
            Some("etag:W/\"v1\""),
            "etag:\"v1\"",
        )
        .unwrap();
        verify_http_version_pin(
            "https://example.com/t",
            Some("etag:\"v1\""),
            "etag:W/\"v1\"",
        )
        .unwrap();
        verify_http_version_pin(
            "https://example.com/t",
            Some("lm:Wed, 01 Jan 2025 00:00:00 GMT|42"),
            "lm:Wed, 01 Jan 2025 00:00:00 GMT|",
        )
        .unwrap();
        let error = verify_http_version_pin(
            "https://example.com/t",
            Some("lm:Wed, 01 Jan 2025 00:00:00 GMT|42"),
            "lm:Wed, 01 Jan 2025 00:00:00 GMT|43",
        )
        .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
        let error =
            verify_http_version_pin("https://example.com/t", Some("etag:\"v1\""), "etag:\"v2\"")
                .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
    }

    #[test]
    fn an_s3_latest_pointer_requires_the_exact_canonical_and_a_nonempty_version() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::an_s3_latest_pointer_requires_the_exact_canonical_and_a_nonempty_version"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        runtime.block_on(async {
            let cache = CacheContext::new(None);
            let canonical = "s3://bucket/a";
            write_latest_s3_version(&cache, canonical, "s3://bucket/ab@v1")
                .await
                .unwrap();
            assert_eq!(
                read_latest_s3_version(&cache, canonical).await.unwrap(),
                None
            );
            write_latest_s3_version(&cache, canonical, "s3://bucket/a@")
                .await
                .unwrap();
            assert_eq!(
                read_latest_s3_version(&cache, canonical).await.unwrap(),
                None
            );
            write_latest_s3_version(&cache, canonical, "s3://bucket/a@v1")
                .await
                .unwrap();
            assert_eq!(
                read_latest_s3_version(&cache, canonical)
                    .await
                    .unwrap()
                    .as_deref(),
                Some("s3://bucket/a@v1")
            );
        });
    }

    #[test]
    fn s3_sidecar_403_is_absent_while_data_403_stays_fatal() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::s3_sidecar_403_is_absent_while_data_403_stays_fatal"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"etag\"".to_owned()),
                version_id: Some("v1".to_owned()),
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(crate::dataset::remote::s3::S3Error::new(
                RemoteErrorKind::AuthDenied,
                "sidecar denied",
            )));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"data"))));
        let resolved = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/sidecar.jsonl?versionId=v1").unwrap(),
                Some("mooncake_trace"),
                &transport,
            ))
            .unwrap();
        assert_eq!(std::fs::read(resolved.local_path).unwrap(), b"data");

        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: None,
                version_id: None,
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(crate::dataset::remote::s3::S3Error::new(
                RemoteErrorKind::AuthDenied,
                "data denied",
            )));
        let error = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/forbidden.jsonl").unwrap(),
                Some("mooncake_trace"),
                &transport,
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::AuthDenied);
    }

    #[test]
    fn versioned_s3_cache_hits_do_not_download_the_data_object_again() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::versioned_s3_cache_hits_do_not_download_the_data_object_again"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, &root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let reference = RemoteRef::parse("s3://my-traces/cached.jsonl?versionId=v1").unwrap();
        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"etag\"".to_owned()),
                version_id: Some("v1".to_owned()),
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"data"))));
        runtime
            .block_on(resolve_s3_with_transport(
                &reference,
                Some("mooncake_trace"),
                &transport,
            ))
            .unwrap();
        assert!(
            runtime
                .block_on(read_latest_s3_version(
                    &CacheContext::new(Some(root.as_path())),
                    "s3://my-traces/cached.jsonl"
                ))
                .unwrap()
                .is_none(),
            "an explicitly old version must not become the moving latest pointer"
        );

        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"etag\"".to_owned()),
                version_id: Some("v1".to_owned()),
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        let resolved = runtime
            .block_on(resolve_s3_with_transport(
                &reference,
                Some("mooncake_trace"),
                &transport,
            ))
            .expect("the versioned entry must not request the data object");
        assert_eq!(std::fs::read(resolved.local_path).unwrap(), b"data");
        assert!(transport.gets.lock().unwrap().is_empty());
    }

    #[test]
    fn changed_s3_sidecar_is_persisted_online_and_used_offline_without_a_data_get() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::changed_s3_sidecar_is_persisted_online_and_used_offline_without_a_data_get"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let reference =
            RemoteRef::parse("s3://my-traces/sidecar-change.jsonl?versionId=v1").unwrap();
        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"etag\"".to_owned()),
                version_id: Some("v1".to_owned()),
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(
                b"{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\"}",
            ))));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"data"))));
        runtime
            .block_on(resolve_s3_with_transport(&reference, None, &transport))
            .unwrap();

        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"etag\"".to_owned()),
                version_id: Some("v1".to_owned()),
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(
                b"{\"aiperf_manifest_version\":1,\"format\":\"single_turn\"}",
            ))));
        let changed = runtime
            .block_on(resolve_s3_with_transport(&reference, None, &transport))
            .expect("a same-version sidecar update must not fetch the data object");
        assert_eq!(changed.format.as_deref(), Some("single_turn"));
        assert!(transport.gets.lock().unwrap().is_empty());

        // SAFETY: the isolated child performs no further origin access.
        unsafe { std::env::set_var(REMOTE_OFFLINE_ENV, "1") };
        let offline = runtime
            .block_on(resolve_input_file(reference.raw(), None))
            .unwrap();
        assert_eq!(offline.format.as_deref(), Some("single_turn"));
        assert_eq!(std::fs::read(offline.local_path).unwrap(), b"data");
    }

    #[test]
    fn root_manifest_single_object_offline_uses_the_target_object_key() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::root_manifest_single_object_offline_uses_the_target_object_key"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let transport = FakeS3::default();
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(
                b"{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"path\":\"traces/data.jsonl\"}",
            ))));
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: Some("\"etag\"".to_owned()),
                version_id: Some("v1".to_owned()),
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"data"))));
        let resolved = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/chat/").unwrap(),
                None,
                &transport,
            ))
            .unwrap();
        assert_eq!(
            resolved.pinned_ref,
            "s3://my-traces/chat/traces/data.jsonl?versionId=v1"
        );

        // SAFETY: the isolated child performs no further origin access.
        unsafe { std::env::set_var(REMOTE_OFFLINE_ENV, "1") };
        let offline = runtime
            .block_on(resolve_input_file("s3://my-traces/chat/", None))
            .unwrap();
        let filename = offline
            .local_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert!(filename.starts_with("data."), "{filename}");
        assert!(filename.ends_with(".jsonl"), "{filename}");
        assert_eq!(
            offline.pinned_ref,
            "s3://my-traces/chat/traces/data.jsonl?versionId=v1"
        );
        assert_eq!(std::fs::read(offline.local_path).unwrap(), b"data");
    }

    #[test]
    fn unversioned_s3_changed_bytes_fail_before_replacing_the_pinned_entry() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::unversioned_s3_changed_bytes_fail_before_replacing_the_pinned_entry"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let reference = RemoteRef::parse("s3://my-traces/unversioned.jsonl").unwrap();
        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: None,
                version_id: None,
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"old"))));
        let first = runtime
            .block_on(resolve_s3_with_transport(
                &reference,
                Some("mooncake_trace"),
                &transport,
            ))
            .unwrap();

        let transport = FakeS3::default();
        transport.heads.lock().unwrap().push_back(Ok(
            crate::dataset::remote::s3::S3ObjectMetadata {
                etag: None,
                version_id: None,
            },
        ));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        transport
            .gets
            .lock()
            .unwrap()
            .push_back(Ok(s3_bytes(Bytes::from_static(b"new"))));
        let error = runtime
            .block_on(resolve_s3_with_transport_and_constraints(
                &CacheContext::new(None),
                &reference,
                Some("mooncake_trace"),
                &transport,
                ResolveConstraints {
                    expected_version: Some("unversioned"),
                    expected_sha256: Some(&first.sha256),
                    ..ResolveConstraints::default()
                },
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::NotFound);
        assert_eq!(std::fs::read(&first.local_path).unwrap(), b"old");
        let cached = runtime
            .block_on(read_s3_cache_entry(
                &CacheContext::new(None),
                &format!("{}@unversioned", reference.canonical()),
                &reference.canonical(),
            ))
            .unwrap()
            .unwrap();
        assert_eq!(cached.data.sha256, first.sha256);
    }

    #[test]
    fn an_explicitly_missing_s3_version_is_revision_not_found() {
        let transport = FakeS3::default();
        transport
            .heads
            .lock()
            .unwrap()
            .push_back(Err(s3_not_found()));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let error = runtime
            .block_on(resolve_s3_with_transport(
                &RemoteRef::parse("s3://my-traces/missing.jsonl?versionId=gone").unwrap(),
                None,
                &transport,
            ))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::RevisionNotFound);
    }

    #[cfg(unix)]
    #[test]
    fn an_unsafe_s3_cache_root_fails_before_aws_client_or_origin_access() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::an_unsafe_s3_cache_root_fails_before_aws_client_or_origin_access"
            ),
            &[
                ("AWS_EC2_METADATA_DISABLED", Some("true")),
                ("AWS_ACCESS_KEY_ID", Some("test")),
                ("AWS_SECRET_ACCESS_KEY", Some("test")),
            ],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let real = temporary.path().join("real");
        let link = temporary.path().join("link");
        std::fs::create_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, &link) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let error = runtime
            .block_on(resolve_input_file("s3://bucket/trace.jsonl", None))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::UnsafePath);
    }

    #[test]
    fn a_cache_entry_round_trips_through_its_metadata() {
        let entry = CacheEntry {
            canonical: None,
            object_key: None,
            data: CachedFile {
                sha256: "a".repeat(64),
                size_bytes: 42,
                validator: Some("etag:\"v1\"".to_owned()),
            },
            sidecar: Some(CachedFile {
                sha256: "b".repeat(64),
                size_bytes: 7,
                validator: Some("lm:Mon, 01 Jan 2026 00:00:00 GMT|7".to_owned()),
            }),
            pinned_ref: None,
            resolved_version: None,
            format: None,
            root_manifest: false,
            directory: None,
        };
        let value = entry_to_value(&entry);
        assert_eq!(entry_from_value(&value), Some(entry));
    }

    /// An entry written by another schema version is a miss, so a superseded
    /// entry is re-downloaded instead of trusted.
    #[test]
    fn an_entry_from_another_schema_version_is_a_miss() {
        let entry = CacheEntry {
            canonical: None,
            object_key: None,
            data: CachedFile {
                sha256: "a".repeat(64),
                size_bytes: 1,
                validator: None,
            },
            sidecar: None,
            pinned_ref: None,
            resolved_version: None,
            format: None,
            root_manifest: false,
            directory: None,
        };
        let mut value = entry_to_value(&entry);
        value["version"] = serde_json::Value::from(CACHE_ENTRY_VERSION + 1);
        assert_eq!(entry_from_value(&value), None);
    }

    /// A malformed validator must not turn a usable entry into a request
    /// header; it is dropped, and the entry stays usable but unversioned.
    #[test]
    fn a_malformed_validator_is_dropped_not_rejected() {
        let mut value = entry_to_value(&CacheEntry {
            canonical: None,
            object_key: None,
            data: CachedFile {
                sha256: "a".repeat(64),
                size_bytes: 1,
                validator: None,
            },
            sidecar: None,
            pinned_ref: None,
            resolved_version: None,
            format: None,
            root_manifest: false,
            directory: None,
        });
        value["data"]["validator"] = serde_json::Value::from("etag:\"v1\"\r\nX-Injected: yes");
        let entry = entry_from_value(&value).expect("the bytes are still usable");
        assert_eq!(entry.data.validator, None);
        assert!(!is_safe_validator("etag:\"v1\"\r\nX-Injected: yes"));
        assert!(!is_safe_validator("not-a-validator"));
        assert!(is_safe_validator("etag:\"v1\""));
        assert!(is_safe_validator("lm:Mon, 01 Jan 2026 00:00:00 GMT|42"));
    }

    /// A cached entry's file paths are derived, never read from the metadata,
    /// so a tampered entry cannot point the resolver outside its directory.
    #[test]
    fn cached_paths_stay_inside_the_entry_directory() {
        let cache = CacheContext::new(None);
        let key = "https://example.com/traces/chat.jsonl";
        let directory = entry_directory(&cache, key);
        assert!(data_path(&cache, key, "chat.jsonl", &"a".repeat(64)).starts_with(&directory));
        assert!(sidecar_path(&cache, key, &"a".repeat(64)).starts_with(&directory));
        assert_eq!(
            data_path(&cache, key, "chat.jsonl", "abc")
                .file_name()
                .unwrap(),
            "chat.abc.jsonl"
        );
    }

    /// A cached digest satisfies a manifest only when the manifest declares no
    /// digest or declares exactly that one.
    #[test]
    fn a_declared_digest_gate_rejects_a_changed_manifest() {
        let digest = "a".repeat(64);
        let manifest = Manifest::parse(
            format!(r#"{{"aiperf_manifest_version":1,"format":"x","sha256":"{digest}"}}"#)
                .as_bytes(),
            ManifestKind::Sidecar,
            "https://example.com/t.jsonl",
        )
        .unwrap();
        assert!(digest_satisfies(Some(&manifest), &digest));
        assert!(!digest_satisfies(Some(&manifest), &"b".repeat(64)));
        assert!(digest_satisfies(None, &digest));
    }

    #[tokio::test]
    async fn userinfo_authenticates_sidecar_and_preserves_block_size() {
        use std::io::{Read as _, Write as _};
        for (userinfo, expected_authorization) in [
            ("user:pass", "Basic dXNlcjpwYXNz"),
            ("u%FFx:p", "Basic dSVGRng6cA=="),
            ("u%C3x:p", "Basic dSVDM3g6cA=="),
        ] {
            let cache = tempfile::tempdir().expect("remote cache");
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("origin listener");
            let address = listener.local_addr().expect("origin address");
            let server = std::thread::spawn(move || {
                for _ in 0..3 {
                    let (mut stream, _) = listener.accept().expect("accept origin request");
                    let mut buffer = [0_u8; 4096];
                    let count = stream.read(&mut buffer).expect("read origin request");
                    let request = String::from_utf8_lossy(&buffer[..count]);
                    let authorization = request
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("authorization")
                                .then(|| value.trim())
                        })
                        .expect("Authorization header");
                    assert_eq!(
                        authorization, expected_authorization,
                        "basic-auth userinfo must reach every origin request: {request}"
                    );
                    let body = if request.contains(".aiperf.json") {
                        "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"block_size\":128}"
                    } else {
                        "{\"timestamp\":1,\"input\":\"hello\"}\n"
                    };
                    let content_length = body.len();
                    let wire_body = if request.starts_with("HEAD ") {
                        ""
                    } else {
                        body
                    };
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {content_length}\r\nContent-Type: application/json\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n{wire_body}",
                    )
                    .expect("write origin response");
                }
            });
            let reference = format!("http://{userinfo}@{address}/data.jsonl");
            let resolved = resolve_with_fetcher_and_constraints(
                &reference,
                Some("mooncake_trace"),
                Arc::new(HttpDatasetFetcher::default()),
                ResolveConstraints {
                    cache_root: Some(cache.path()),
                    ..ResolveConstraints::default()
                },
            )
            .await
            .unwrap_or_else(|error| panic!("userinfo {userinfo} must resolve: {error}"));
            assert_eq!(
                resolved.manifest.and_then(|manifest| manifest.block_size),
                Some(128)
            );
            server.join().expect("origin server");
        }
    }

    struct SigningOnlyStatusFetcher {
        status: u16,
        requests: std::sync::Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl DatasetFetcher for SigningOnlyStatusFetcher {
        async fn fetch(
            &self,
            _url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::error::Result<bytes::Bytes> {
            panic!("the conditional test path owns every request")
        }

        async fn fetch_uncached(
            &self,
            _url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::error::Result<bytes::Bytes> {
            panic!("the conditional test path owns every request")
        }

        async fn fetch_conditional(
            &self,
            url: &str,
            _bearer_token: Option<&str>,
            _validator: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::error::Result<FetchOutcome> {
            self.requests.lock().unwrap().push(url.to_owned());
            if url.ends_with(SIDECAR_SUFFIX) {
                return Err(crate::dataset::error::DatasetError::HttpStatus {
                    status: self.status,
                    message: String::new(),
                    error_code: None,
                    error_type: "http".to_owned(),
                    public_message: None,
                });
            }
            Ok(FetchOutcome {
                bytes: Some(bytes::Bytes::from_static(b"{\"timestamp\":1}\n")),
                validator: None,
                version: None,
                revision: None,
                from_cache: false,
            })
        }
    }

    #[tokio::test]
    async fn signing_only_sidecar_http_errors_are_absent_not_fatal() {
        for status in [400, 405, 409] {
            let cache = tempfile::tempdir().expect("remote cache");
            let fetcher = Arc::new(SigningOnlyStatusFetcher {
                status,
                requests: std::sync::Mutex::new(Vec::new()),
            });
            let resolved = resolve_with_fetcher_and_constraints(
                "https://bucket.test/data.jsonl?X-Amz-Signature=secret",
                Some("mooncake_trace"),
                fetcher.clone(),
                ResolveConstraints {
                    cache_root: Some(cache.path()),
                    ..ResolveConstraints::default()
                },
            )
            .await
            .unwrap_or_else(|error| panic!("HTTP {status} must permit signed data: {error}"));
            assert!(resolved.manifest.is_none(), "HTTP {status}");
            assert_eq!(
                std::fs::read(resolved.local_path).expect("materialized data"),
                b"{\"timestamp\":1}\n"
            );
            let requests = fetcher.requests.lock().unwrap();
            assert_eq!(requests.len(), 2, "HTTP {status}: {requests:?}");
            assert!(requests[0].ends_with(SIDECAR_SUFFIX));
            assert!(!requests[0].contains("X-Amz-Signature"));
            assert!(requests[1].contains("X-Amz-Signature=secret"));
        }
        for status in [429, 500] {
            let cache = tempfile::tempdir().expect("remote cache");
            let fetcher = Arc::new(SigningOnlyStatusFetcher {
                status,
                requests: std::sync::Mutex::new(Vec::new()),
            });
            let _error = resolve_with_fetcher_and_constraints(
                "https://bucket.test/data.jsonl?X-Amz-Signature=secret",
                Some("mooncake_trace"),
                fetcher.clone(),
                ResolveConstraints {
                    cache_root: Some(cache.path()),
                    ..ResolveConstraints::default()
                },
            )
            .await
            .expect_err("throttling and server errors must not discard a manifest");
            let requests = fetcher.requests.lock().unwrap();
            assert_eq!(requests.len(), 3, "HTTP {status}: {requests:?}");
            assert!(requests.iter().all(|url| url.ends_with(SIDECAR_SUFFIX)));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn empty_query_sidecar_statuses_follow_absence_contract() {
        for status in [400, 405, 409] {
            let cache = tempfile::tempdir().expect("remote cache");
            let fetcher = Arc::new(SigningOnlyStatusFetcher {
                status,
                requests: std::sync::Mutex::new(Vec::new()),
            });
            let resolved = resolve_with_fetcher_and_constraints(
                "https://bucket.test/data.jsonl?",
                Some("mooncake_trace"),
                fetcher.clone(),
                ResolveConstraints {
                    cache_root: Some(cache.path()),
                    ..ResolveConstraints::default()
                },
            )
            .await
            .unwrap_or_else(|error| panic!("HTTP {status} must mean no sidecar: {error}"));
            assert!(resolved.manifest.is_none(), "HTTP {status}");
            assert_eq!(
                std::fs::read(resolved.local_path).expect("materialized data"),
                b"{\"timestamp\":1}\n"
            );
            assert_eq!(fetcher.requests.lock().unwrap().len(), 2, "HTTP {status}");
        }
        for status in [429, 500] {
            let cache = tempfile::tempdir().expect("remote cache");
            let fetcher = Arc::new(SigningOnlyStatusFetcher {
                status,
                requests: std::sync::Mutex::new(Vec::new()),
            });
            let _error = resolve_with_fetcher_and_constraints(
                "https://bucket.test/data.jsonl?",
                Some("mooncake_trace"),
                fetcher.clone(),
                ResolveConstraints {
                    cache_root: Some(cache.path()),
                    ..ResolveConstraints::default()
                },
            )
            .await
            .expect_err("throttling and server errors must not discard a manifest");
            let requests = fetcher.requests.lock().unwrap();
            assert_eq!(requests.len(), 3, "HTTP {status}: {requests:?}");
            assert!(
                requests.iter().all(|url| url.ends_with(SIDECAR_SUFFIX)),
                "HTTP {status} must never reach the data object: {requests:?}"
            );
        }
    }

    #[tokio::test]
    async fn userinfo_signing_sidecar_statuses_follow_absence_contract() {
        for status in [400, 405, 409] {
            let cache = tempfile::tempdir().expect("remote cache");
            let fetcher = Arc::new(SigningOnlyStatusFetcher {
                status,
                requests: std::sync::Mutex::new(Vec::new()),
            });
            let resolved = resolve_with_fetcher_and_constraints(
                "https://user:pass@bucket.test/data.jsonl?X-Amz-Signature=secret",
                Some("mooncake_trace"),
                fetcher.clone(),
                ResolveConstraints {
                    cache_root: Some(cache.path()),
                    ..ResolveConstraints::default()
                },
            )
            .await
            .unwrap_or_else(|error| panic!("HTTP {status} must mean no sidecar: {error}"));
            assert!(resolved.manifest.is_none(), "HTTP {status}");
            assert_eq!(fetcher.requests.lock().unwrap().len(), 2, "HTTP {status}");
        }
        for status in [429, 500] {
            let cache = tempfile::tempdir().expect("remote cache");
            let fetcher = Arc::new(SigningOnlyStatusFetcher {
                status,
                requests: std::sync::Mutex::new(Vec::new()),
            });
            let _error = resolve_with_fetcher_and_constraints(
                "https://user:pass@bucket.test/data.jsonl?X-Amz-Signature=secret",
                Some("mooncake_trace"),
                fetcher.clone(),
                ResolveConstraints {
                    cache_root: Some(cache.path()),
                    ..ResolveConstraints::default()
                },
            )
            .await
            .expect_err("Basic-auth userinfo does not make throttling an absent sidecar");
            let requests = fetcher.requests.lock().unwrap();
            assert_eq!(requests.len(), 3, "HTTP {status}: {requests:?}");
            assert!(requests.iter().all(|url| url.ends_with(SIDECAR_SUFFIX)));
        }
    }

    #[tokio::test]
    async fn invalid_userinfo_fails_before_netrc_or_any_origin_request() {
        let cache = tempfile::tempdir().expect("remote cache");
        let netrc = cache.path().join("netrc");
        std::fs::write(&netrc, "machine 127.0.0.1 login ambient password canary\n")
            .expect("ambient netrc canary");
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::invalid_userinfo_fails_before_netrc_or_any_origin_request"
            ),
            &[
                (
                    "AIPERF_DATASET_REMOTE_CACHE_DIR",
                    Some(cache.path().to_str().expect("UTF-8 remote cache path")),
                ),
                ("NETRC", Some(netrc.to_str().expect("UTF-8 netrc path"))),
            ],
        ) {
            return;
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("origin listener");
        listener.set_nonblocking(true).expect("nonblocking origin");
        let address = listener.local_addr().expect("origin address");
        for (userinfo, expected_message) in [
            ("us%3Aer:pass", "RFC 7617"),
            ("user:p%E2%82%ACss", "latin-1"),
        ] {
            let reference = format!("http://{userinfo}@{address}/data.jsonl");
            let error = resolve_with_fetcher(
                &reference,
                Some("mooncake_trace"),
                Arc::new(HttpDatasetFetcher::default().with_trust_env(true)),
            )
            .await
            .expect_err("invalid userinfo must fail before I/O");
            let message = error.to_string();
            assert!(message.contains(expected_message), "{message}");
            assert!(!message.contains("canary"), "{message}");
            assert!(
                listener.accept().is_err(),
                "invalid userinfo dispatched a request for {userinfo}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn cache_ancestors_require_trusted_ownership_and_sticky_writable_directories() {
        let effective_uid = 1000;
        assert_eq!(ancestor_trust_problem(0o755, 0, effective_uid), None);
        assert_eq!(
            ancestor_trust_problem(0o755, effective_uid, effective_uid),
            None
        );
        assert_eq!(ancestor_trust_problem(0o1777, 0, effective_uid), None);
        assert!(ancestor_trust_problem(0o777, 0, effective_uid).is_some());
        assert!(ancestor_trust_problem(0o755, effective_uid + 1, effective_uid).is_some());
        assert!(ancestor_trust_problem(0o1777, effective_uid + 1, effective_uid).is_some());
        assert_eq!(
            root_trust_problem(0o700, effective_uid, effective_uid),
            None
        );
        assert!(root_trust_problem(0o700, 0, effective_uid).is_some());
        assert!(root_trust_problem(0o770, effective_uid, effective_uid).is_some());
        assert!(root_trust_problem(0o1777, effective_uid, effective_uid).is_some());
    }

    #[cfg(unix)]
    #[test]
    fn a_planted_staging_link_is_not_followed_or_cleaned_up() {
        let temporary = trusted_tempdir();
        let entry_path = temporary.path().join("entry");
        std::fs::create_dir(&entry_path).unwrap();
        let directory =
            aiperf_core::fsio::artifact_file::open_directory_no_follow(&entry_path).unwrap();
        let target = temporary.path().join("target");
        std::fs::write(&target, b"unchanged").unwrap();
        let staging = format!(".aiperf-remote-{}.fixed.tmp", std::process::id());
        std::os::unix::fs::symlink(&target, entry_path.join(&staging)).unwrap();

        write_in_open_directory(&directory, &entry_path, "data.jsonl", b"new bytes", "fixed")
            .unwrap_err();

        assert_eq!(std::fs::read(&target).unwrap(), b"unchanged");
        assert!(
            std::fs::symlink_metadata(entry_path.join(&staging))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(!entry_path.join("data.jsonl").exists());
    }

    #[cfg(unix)]
    #[test]
    fn publication_replaces_a_data_link_without_touching_its_target() {
        let temporary = trusted_tempdir();
        let entry_path = temporary.path().join("entry");
        std::fs::create_dir(&entry_path).unwrap();
        let directory =
            aiperf_core::fsio::artifact_file::open_directory_no_follow(&entry_path).unwrap();
        let target = temporary.path().join("target");
        std::fs::write(&target, b"unchanged").unwrap();
        std::os::unix::fs::symlink(&target, entry_path.join("data.jsonl")).unwrap();

        write_in_open_directory(&directory, &entry_path, "data.jsonl", b"new bytes", "fixed")
            .unwrap();

        assert_eq!(std::fs::read(&target).unwrap(), b"unchanged");
        assert_eq!(
            std::fs::read(entry_path.join("data.jsonl")).unwrap(),
            b"new bytes"
        );
        assert!(
            !std::fs::symlink_metadata(entry_path.join("data.jsonl"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[test]
    fn dag_jsonl_s3_stop_precedes_object_and_prefix_data_access() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        for (reference, manifest_key, object_key) in [
            (
                "s3://my-traces/dag.jsonl",
                "dag.jsonl.aiperf.json",
                "dag.jsonl",
            ),
            ("s3://my-traces/", "aiperf.json", "trace"),
        ] {
            let transport = FakeS3::default();
            transport
                .heads
                .lock()
                .unwrap()
                .push_back(Ok(crate::dataset::remote::s3::S3ObjectMetadata::default()));
            let manifest = if manifest_key == ROOT_MANIFEST_NAME {
                br#"{"aiperf_manifest_version":1,"format":"dag_jsonl","path":"trace"}"#.as_slice()
            } else {
                br#"{"aiperf_manifest_version":1,"format":"dag_jsonl"}"#.as_slice()
            };
            transport
                .gets
                .lock()
                .unwrap()
                .push_back(Ok(crate::dataset::remote::s3::S3Object {
                    bytes: Bytes::from_static(manifest),
                }));
            let error = runtime
                .block_on(resolve_s3_with_transport_and_constraints(
                    &CacheContext::new(None),
                    &RemoteRef::parse(reference).unwrap(),
                    None,
                    &transport,
                    ResolveConstraints::default(),
                ))
                .unwrap_err();
            assert!(
                error.to_string().contains("explicit stop condition"),
                "{error}"
            );
            let calls = transport.calls.lock().unwrap();
            assert!(
                calls
                    .iter()
                    .any(|call| call.starts_with(&format!("GET my-traces/{manifest_key} ")))
            );
            assert!(
                !calls
                    .iter()
                    .any(|call| call.starts_with(&format!("GET my-traces/{object_key} "))),
                "{calls:?}"
            );
        }
    }

    #[test]
    fn transient_resolution_retries_three_attempts_without_real_waiting() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut attempts = 0;
        let value = runtime
            .block_on(with_transient_retry(
                || {
                    attempts += 1;
                    let attempt = attempts;
                    async move {
                        if attempt < 3 {
                            Err(RemoteError::new(
                                "https://example.test/data",
                                RemoteErrorKind::Transient,
                                RemoteStage::Access,
                                "temporary",
                                "retry",
                            ))
                        } else {
                            Ok(42)
                        }
                    }
                },
                &[std::time::Duration::ZERO, std::time::Duration::ZERO],
            ))
            .unwrap();
        assert_eq!(value, 42);
        assert_eq!(attempts, 3);
    }

    #[cfg(unix)]
    #[test]
    fn concurrent_missing_root_creation_converges_on_a_private_directory() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::concurrent_missing_root_creation_converges_on_a_private_directory"
            ),
            &[],
        ) {
            return;
        }
        use std::os::unix::fs::MetadataExt;

        let temporary = trusted_tempdir();
        let root = temporary.path().join("nested").join("cache");
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, &root) };
        let cache = CacheContext::new(None);
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for _ in 0..4 {
                workers.push(scope.spawn(|| {
                    let directory = open_trusted_cache_root(&cache, true).unwrap().unwrap();
                    verify_cache_root_directory(&directory, &root).unwrap();
                }));
            }
            for worker in workers {
                worker.join().unwrap();
            }
        });
        assert_eq!(std::fs::metadata(&root).unwrap().mode() & 0o777, 0o700);
    }

    #[test]
    fn a_download_lock_excludes_a_competing_acquisition_until_drop() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_download_lock_excludes_a_competing_acquisition_until_drop"
            ),
            &[],
        ) {
            return;
        }
        let temporary = trusted_tempdir();
        let root = temporary.path().canonicalize().unwrap();
        // SAFETY: this unit test is the only writer in its isolated child.
        unsafe { std::env::set_var(REMOTE_CACHE_DIR_ENV, root) };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let cache = CacheContext::new(None);
        let key = "https://example.test/locked.jsonl";
        let first = runtime
            .block_on(acquire_download_lock_with_limit(&cache, key, 0))
            .unwrap();
        let error = runtime
            .block_on(acquire_download_lock_with_limit(&cache, key, 0))
            .unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::Transient);
        assert!(error.what.contains(DOWNLOAD_LOCK_TIMEOUT_MESSAGE));
        drop(first);
        runtime
            .block_on(acquire_download_lock_with_limit(&cache, key, 0))
            .unwrap();
    }

    fn inventory(paths: &[&str]) -> std::collections::BTreeMap<String, Option<u64>> {
        paths
            .iter()
            .map(|path| ((*path).to_owned(), None))
            .collect()
    }

    #[test]
    fn manifest_less_hf_layout_descends_and_selects_train() {
        let files = inventory(&[
            "config/test/000.parquet",
            "config/train/000.parquet",
            "config/train/001.parquet",
        ]);
        let (folder, shards) = discover_parquet_layout("", &files, "hf://org/repo").unwrap();
        assert_eq!(folder, "config/train");
        assert_eq!(
            shards,
            ["config/train/000.parquet", "config/train/001.parquet"]
        );
    }

    #[test]
    fn push_to_hub_shards_prefer_train_over_validation() {
        let names = vec![
            "validation-00000-of-00001.parquet".to_owned(),
            "train-00000-of-00002.parquet".to_owned(),
            "train-00001-of-00002.parquet".to_owned(),
        ];
        assert_eq!(
            select_data_shards(&names, "hf://org/repo").unwrap(),
            Some(vec![
                "train-00000-of-00002.parquet".to_owned(),
                "train-00001-of-00002.parquet".to_owned(),
            ])
        );
    }

    #[test]
    fn ambiguous_manifest_less_datasets_fail_with_a_choice() {
        let files = inventory(&[
            "first/train-00000-of-00001.parquet",
            "second/train-00000-of-00001.parquet",
        ]);
        let error = discover_parquet_layout("", &files, "hf://org/repo").unwrap_err();
        assert!(error.what.contains("several datasets"), "{error}");
        assert!(error.hint.contains("first, second"), "{error}");
    }
}
