// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reference HTTP resolution for interleaved same-process A/B.
//!
//! The benchmark alternates this reference algorithm and the production
//! resolver and requires identical resolved bytes and identity before
//! measurements begin.

use std::path::Path;
use std::path::PathBuf;

use aiperf_workloads::dataset::fetch::DatasetFetcher;
use aiperf_workloads::dataset::remote::Manifest;
use aiperf_workloads::dataset::remote::ManifestKind;
use aiperf_workloads::dataset::remote::RemoteError;
use aiperf_workloads::dataset::remote::RemoteErrorKind;
use aiperf_workloads::dataset::remote::RemoteRef;
use aiperf_workloads::dataset::remote::RemoteStage;
use aiperf_workloads::dataset::remote::ResolvedInput;
use aiperf_workloads::dataset::remote::manifest::SIDECAR_SUFFIX;
use sha2::Digest;
use sha2::Sha256;

/// Environment variable naming the remote-reference cache root.
const REMOTE_CACHE_DIR_ENV: &str = "AIPERF_DATASET_REMOTE_CACHE_DIR";

/// Reference implementation of the http(s) resolve arm.
pub async fn resolve(
    reference: &str,
    authored_format: Option<&str>,
    fetcher: &dyn DatasetFetcher,
) -> Result<ResolvedInput, RemoteError> {
    let parsed = RemoteRef::parse(reference).map_err(|error| {
        RemoteError::new(
            reference,
            RemoteErrorKind::NotFound,
            RemoteStage::Parse,
            error.what,
            "Pass an hf://, s3://, or https:// reference, or a local path",
        )
    })?;
    resolve_http(&parsed, authored_format, fetcher).await
}

async fn resolve_http(
    reference: &RemoteRef,
    authored_format: Option<&str>,
    fetcher: &dyn DatasetFetcher,
) -> Result<ResolvedInput, RemoteError> {
    let display = reference.display();
    let url = reference.parsed().location.clone();
    let manifest = sidecar_manifest(reference, fetcher).await?;
    let format = reconcile_format(&display, authored_format, manifest.as_ref())?;
    let bytes = fetcher
        .fetch_uncached(&url, None, None)
        .await
        .map_err(|error| http_error(&display, error))?;
    let sha256 = hex_digest(&bytes);
    verify_declared_digest(&display, manifest.as_ref(), &sha256, false)?;
    let local_path = store(&reference.canonical(), &file_name_of(&url), &sha256, &bytes).await?;
    Ok(ResolvedInput {
        local_path,
        format,
        pinned_ref: format!("{display}#sha256={sha256}"),
        manifest,
        sha256: sha256.clone(),
        data_is_dir: false,
        layout: None,
        resolved_version: "unversioned".to_owned(),
        files: vec![aiperf_workloads::dataset::remote::ResolvedFile {
            path: file_name_of(&url),
            sha256: sha256.clone(),
            size_bytes: bytes.len() as u64,
        }],
        manifest_sha256: None,
        prefix_first_record_has_timestamp: None,
    })
}

async fn sidecar_manifest(
    reference: &RemoteRef,
    fetcher: &dyn DatasetFetcher,
) -> Result<Option<Manifest>, RemoteError> {
    let url = reference.parsed().location.clone();
    let display = reference.display();
    if url.contains('?') {
        return Ok(None);
    }
    let sidecar = format!("{url}{SIDECAR_SUFFIX}");
    let bytes = match fetcher.fetch_uncached(&sidecar, None, None).await {
        Ok(bytes) => bytes,
        Err(aiperf_workloads::dataset::error::DatasetError::HttpStatus {
            status: 401 | 403 | 404 | 410,
            ..
        }) => {
            return Ok(None);
        }
        Err(error) => return Err(http_error(&display, error)),
    };
    if looks_like_html(&bytes) {
        return Ok(None);
    }
    Manifest::parse(&bytes, ManifestKind::Sidecar, &display).map(Some)
}

fn looks_like_html(bytes: &[u8]) -> bool {
    matches!(
        bytes
            .iter()
            .copied()
            .find(|byte| !byte.is_ascii_whitespace()),
        Some(b'<')
    )
}

fn reconcile_format(
    display: &str,
    authored_format: Option<&str>,
    manifest: Option<&Manifest>,
) -> Result<Option<String>, RemoteError> {
    let declared = manifest.and_then(|manifest| manifest.format.clone());
    match (authored_format.filter(|value| !value.is_empty()), declared) {
        (Some(authored), Some(declared)) if authored != declared => Err(RemoteError::new(
            display,
            RemoteErrorKind::ManifestInvalid,
            RemoteStage::Access,
            format!(
                "its manifest declares format '{declared}', but --custom-dataset-type is \
                 '{authored}'"
            ),
            "Pass the format the manifest declares, or drop --custom-dataset-type",
        )),
        (authored, declared) => Ok(authored.map(str::to_owned).or(declared)),
    }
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

fn http_error(display: &str, error: aiperf_workloads::dataset::error::DatasetError) -> RemoteError {
    let (kind, what) = match &error {
        aiperf_workloads::dataset::error::DatasetError::HttpStatus { status, .. } => match status {
            401 => (
                RemoteErrorKind::AuthMissing,
                "the server requires authentication (HTTP 401)".to_owned(),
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
    RemoteError::new(
        display,
        kind,
        RemoteStage::Access,
        what,
        "Check the reference and retry",
    )
}

async fn store(key: &str, name: &str, digest: &str, bytes: &[u8]) -> Result<PathBuf, RemoteError> {
    let directory = cache_root().join(hex_digest(key.as_bytes()));
    tokio::fs::create_dir_all(&directory)
        .await
        .map_err(|error| store_error(&directory, error))?;
    let path = directory.join(cached_file_name(name, digest));
    let temporary = directory.join(format!(
        ".{name}.{digest}.{}.{}.tmp",
        std::process::id(),
        unique_suffix()
    ));
    if let Err(error) = tokio::fs::write(&temporary, bytes).await {
        let _ = tokio::fs::remove_file(&temporary).await;
        return Err(store_error(&temporary, error));
    }
    if let Err(error) = tokio::fs::rename(&temporary, &path).await {
        let _ = tokio::fs::remove_file(&temporary).await;
        return Err(store_error(&path, error));
    }
    Ok(path)
}

fn cached_file_name(name: &str, digest: &str) -> String {
    let path = Path::new(name);
    match (path.file_stem(), path.extension()) {
        (Some(stem), Some(extension)) if !stem.is_empty() && !extension.is_empty() => format!(
            "{}.{digest}.{}",
            stem.to_string_lossy(),
            extension.to_string_lossy()
        ),
        _ => format!("{name}.{digest}"),
    }
}

fn unique_suffix() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or_default()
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

fn cache_root() -> PathBuf {
    if let Some(override_dir) =
        aiperf_core::env::read_raw_os(REMOTE_CACHE_DIR_ENV).filter(|value| !value.is_empty())
    {
        return PathBuf::from(override_dir);
    }
    home_directory()
        .map(|home| home.join(".cache").join("aiperf").join("remote"))
        .unwrap_or_else(|| PathBuf::from(".cache/aiperf/remote"))
}

fn home_directory() -> Option<PathBuf> {
    #[cfg(windows)]
    const VARIABLE: &str = "USERPROFILE";
    #[cfg(not(windows))]
    const VARIABLE: &str = "HOME";
    aiperf_core::env::read_raw_os(VARIABLE)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn file_name_of(url: &str) -> String {
    let path = url::Url::parse(url)
        .map(|url| url.path().to_owned())
        .unwrap_or_default();
    let decoded = percent_encoding::percent_decode_str(&path)
        .decode_utf8_lossy()
        .into_owned();
    let name = decoded.rsplit('/').next().unwrap_or_default().to_owned();
    if name.is_empty() || name == "." || name == ".." || name.contains('\\') || name.contains('/') {
        return "download".to_owned();
    }
    if cfg!(windows) && name.contains(':') {
        return "download".to_owned();
    }
    name
}

fn hex_digest(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}
