// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The TUS resumable-upload subset and the small-object storage endpoint
//! (oracle @ `bfc6c005e9a572ba22fd7e2d3b414bf014ae1ab0`).
//!
//! The TUS subset is hand-rolled over the injected [`HubTransport`]: no
//! maintained tus-1.0.0 crate matches Harbor's bearer/origin-pinning/sidecar
//! semantics, and this client inherits the bounded no-redirect transport and
//! deterministic test injection for free.
//!
//! Bearer handling: without a scoped token provider the ordinary hub upload
//! path re-reads the current account token before every request — the shared
//! bearer cache absorbs normal expiry.
//! On a 401 the native client applies a one-shot forced refresh per request
//! (compare-and-clear, then a single retry), a labeled improvement: the oracle only refreshes when a scoped provider is supplied, and
//! the hub upload path supplies none.
//!
//! A PATCH response lacking `Upload-Offset` is a protocol error:
//! accepted-bytes-without-acknowledged-offset is ambiguous state, so the trial
//! fails and the outer resume re-HEADs the authoritative offset. Python AIPerf
//! assumes the whole chunk landed.
//!
//! Deliberate strictness divergence (iv): an initial-resume or resync HEAD
//! `Upload-Offset` greater than the current local file length is a protocol
//! error, and `upload_resumable` preserves its resume sidecar. Required
//! archive/large-log callers propagate the error before finalization; the
//! optional trajectory caller deliberately logs and drops it, removes its
//! sidecar, and finalizes `trajectory_path: None`. An offset exactly equal to
//! the file length is a valid completed upload and clears the sidecar on success.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Duration;

use base64::{Engine, engine::general_purpose};
use reqwest::Method;

use super::UploadError;
use crate::source::hub::authentication::AuthError;
use crate::source::hub::transport::HubTransport;
use crate::source::hub::{HubClient, HubError, HubRequest, HubResponse};

/// The one storage bucket the upload plane writes.
pub const RESULTS_BUCKET: &str = "results";
/// The TUS chunk size.
pub const CHUNK_SIZE: usize = 6 * 1024 * 1024;
/// Above this size the oracle routes an object write to TUS; at or below it,
/// the small multipart endpoint.
pub const SMALL_UPLOAD_THRESHOLD_BYTES: u64 = 6 * 1024 * 1024;
/// The outer per-upload attempt bound — also the
/// per-chunk PATCH trial bound.
const UPLOAD_MAX_ATTEMPTS: u32 = 4;
/// TUS protocol version header value.
const TUS_VERSION: &str = "1.0.0";
/// The response byte bound for TUS control responses (they carry no bulk
/// data; error bodies are read only for the already-exists body match).
const TUS_RESPONSE_BYTES: u64 = 64 * 1024;
/// Per-request TUS deadline (oracle: 60 s read/write).
const TUS_TIMEOUT: Duration = Duration::from_secs(60);

/// The result of one resumable upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TusOutcome {
    /// The object was uploaded (or resumed to completion).
    Uploaded,
    /// The server reported the object already exists; the upload is a
    /// success-skip.
    AlreadyExists,
}

/// The result of one small-object upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmallUploadOutcome {
    /// The object was stored.
    Stored,
    /// The server reported the object already exists (`x-upsert: false`
    /// conflict); a success-skip.
    AlreadyExists,
}

/// Whether the response reports an already-existing object: a 400/409 whose
/// body text matches (oracle `_is_http_already_exists`). The body is inspected
/// only for the match and never surfaces in diagnostics.
fn is_already_exists(response: &HubResponse) -> bool {
    if response.status != 400 && response.status != 409 {
        return false;
    }
    let body = String::from_utf8_lossy(&response.body).to_lowercase();
    body.contains("already exists") || body.contains("asset already exists")
}

/// Sends one TUS request with a currently-valid bearer, applying the one-shot
/// forced refresh on 401 (compare-and-clear the presented token, then retry
/// once — labeled improvement (iii); the exchange itself still fails closed
/// on a definitively rejected key).
fn send_tus<T: HubTransport>(
    client: &HubClient<T>,
    method: Method,
    url: &url::Url,
    extra_headers: &[(String, String)],
    body: Vec<u8>,
) -> Result<HubResponse, UploadError> {
    validate_tus_url(client, url)?;
    for refreshed in [false, true] {
        let token = match client.token()? {
            Some(token) if !token.is_empty() => token,
            _ => return Err(AuthError::NotAuthenticated.into()),
        };
        let mut headers = vec![
            ("Authorization".into(), format!("Bearer {token}")),
            ("Tus-Resumable".into(), TUS_VERSION.into()),
        ];
        headers.extend(extra_headers.iter().cloned());
        let response = client.transport.send(HubRequest {
            method: method.clone(),
            url: url.clone(),
            headers,
            body: body.clone(),
            max_bytes: TUS_RESPONSE_BYTES,
            timeout: TUS_TIMEOUT,
        })?;
        if response.status == 401 && !refreshed {
            // Compare-and-clear: a delayed 401 must not drop a fresher token
            // a concurrent request already installed.
            client.invalidate_bearer(Some(&token));
            continue;
        }
        return Ok(response);
    }
    Err(HubError::Protocol("tus refresh state exhausted").into())
}

/// Never send upload credentials outside the configured storage origin
/// (oracle `_validate_tus_url`): scheme, host and
/// port must equal the configured endpoint's, with no userinfo or fragment.
fn validate_tus_url<T: HubTransport>(
    client: &HubClient<T>,
    url: &url::Url,
) -> Result<(), UploadError> {
    let endpoint = client.config.packages.storage_resumable_endpoint()?;
    let same_origin = url.scheme() == endpoint.scheme()
        && url.host_str() == endpoint.host_str()
        && url.port_or_known_default() == endpoint.port_or_known_default();
    if !same_origin
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err(HubError::Protocol("TUS upload URL left the configured storage origin").into());
    }
    Ok(())
}

/// The `Upload-Metadata` value: comma-joined `key base64(value)` pairs in the
/// oracle's fixed order.
fn encode_metadata(remote_path: &str, content_type: &str) -> String {
    [
        ("bucketName", RESULTS_BUCKET),
        ("objectName", remote_path),
        ("contentType", content_type),
        ("cacheControl", "3600"),
    ]
    .iter()
    .map(|(key, value)| format!("{key} {}", general_purpose::STANDARD.encode(value)))
    .collect::<Vec<_>>()
    .join(",")
}

/// The HEAD response's authoritative offset; a missing header always raises
/// (oracle `_read_upload_offset`).
fn read_upload_offset(response: &HubResponse) -> Result<u64, UploadError> {
    let header = response.upload_offset.as_deref().ok_or(HubError::Protocol(
        "TUS response did not return Upload-Offset",
    ))?;
    header
        .parse::<u64>()
        .map_err(|_| HubError::Protocol("TUS Upload-Offset is not an integer").into())
}

/// A resumed offset cannot describe bytes beyond the local source. Seeking past
/// EOF is valid, so without this bound an oversized offset would skip every
/// PATCH and be mistaken for a completed upload.
fn read_resume_offset(response: &HubResponse, file_size: u64) -> Result<u64, UploadError> {
    let offset = read_upload_offset(response)?;
    if offset > file_size {
        return Err(HubError::Protocol("TUS Upload-Offset exceeds the local file length").into());
    }
    Ok(offset)
}

/// The sidecar byte bound: a TUS URL is a few hundred bytes; anything
/// larger is not a sidecar this client wrote.
const SIDECAR_MAX_BYTES: u64 = 4096;

/// Reads the resume sidecar: the trimmed URL when present and non-empty.
/// The read is bounded, regular-file-only, and no-follow: a planted link or
/// an oversized file is treated as no usable sidecar, never trusted as a
/// resume target.
fn read_sidecar(sidecar: &Path) -> Option<String> {
    let metadata = std::fs::symlink_metadata(sidecar).ok()?;
    if !metadata.file_type().is_file()
        || metadata.file_type().is_symlink()
        || metadata.len() > SIDECAR_MAX_BYTES
    {
        return None;
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let file = options.open(sidecar).ok()?;
    let mut contents = String::new();
    file.take(SIDECAR_MAX_BYTES.saturating_add(1))
        .read_to_string(&mut contents)
        .ok()?;
    if contents.len() as u64 > SIDECAR_MAX_BYTES {
        return None;
    }
    let trimmed = contents.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Writes the resume sidecar 0600 — its content is a bearer-equivalent
/// capability URL, so it is treated as a secret. Creation is
/// no-follow: a planted link at the sidecar path is refused rather than
/// overwritten through.
fn write_sidecar(sidecar: &Path, url: &str) -> Result<(), UploadError> {
    if let Ok(metadata) = std::fs::symlink_metadata(sidecar)
        && metadata.file_type().is_symlink()
    {
        // A planted link is a local integrity violation, not a transient
        // transport failure: fail the trial outright, never retry it.
        return Err(HubError::Protocol("tus sidecar is a symlink").into());
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = options
        .open(sidecar)
        .map_err(|_| HubError::Transport("tus sidecar write"))?;
    use std::io::Write;
    file.write_all(url.as_bytes())
        .map_err(|_| HubError::Transport("tus sidecar write"))?;
    Ok(())
}

/// One upload attempt (the body of the oracle's 4-trial retry loop): resume
/// from the sidecar when it names a live upload, otherwise create; then 6 MiB
/// PATCH chunks with per-chunk re-HEAD resync on transport errors.
fn upload_once<T: HubTransport>(
    client: &HubClient<T>,
    file_path: &Path,
    remote_path: &str,
    content_type: &str,
    sidecar: &Path,
) -> Result<TusOutcome, UploadError> {
    let file_size = std::fs::metadata(file_path)
        .map_err(|_| HubError::Transport("archive stat"))?
        .len();
    let endpoint = client.config.packages.storage_resumable_endpoint()?;

    let mut upload_url = read_sidecar(sidecar);
    let mut offset: u64 = 0;
    if let Some(url) = &upload_url {
        let parsed =
            url::Url::parse(url).map_err(|_| HubError::Protocol("TUS sidecar URL is not a URL"))?;
        let response = send_tus(client, Method::HEAD, &parsed, &[], Vec::new())?;
        if response.status == 404 || response.status == 410 || is_already_exists(&response) {
            // A stale or already-finalized upload is discarded and recreated.
            upload_url = None;
        } else {
            if !(200..=299).contains(&response.status) {
                return Err(HubError::Http(response.status).into());
            }
            offset = read_resume_offset(&response, file_size)?;
        }
    }

    if upload_url.is_none() {
        let _ = std::fs::remove_file(sidecar);
        let response = send_tus(
            client,
            Method::POST,
            &endpoint,
            &[
                ("Upload-Length".into(), file_size.to_string()),
                (
                    "Upload-Metadata".into(),
                    encode_metadata(remote_path, content_type),
                ),
            ],
            Vec::new(),
        )?;
        if is_already_exists(&response) {
            let _ = std::fs::remove_file(sidecar);
            return Ok(TusOutcome::AlreadyExists);
        }
        if !(200..=299).contains(&response.status) {
            return Err(HubError::Http(response.status).into());
        }
        let location = response
            .location
            .as_deref()
            .ok_or(HubError::Protocol("TUS creation did not return a Location"))?;
        let joined = endpoint
            .join(location)
            .map_err(|_| HubError::Protocol("TUS Location is not joinable"))?;
        validate_tus_url(client, &joined)?;
        write_sidecar(sidecar, joined.as_str())?;
        upload_url = Some(joined.as_str().to_owned());
        offset = 0;
    }

    let upload_url = upload_url.ok_or(HubError::Protocol("tus upload URL state"))?;
    let upload_url =
        url::Url::parse(&upload_url).map_err(|_| HubError::Protocol("TUS upload URL"))?;
    let mut file =
        std::fs::File::open(file_path).map_err(|_| HubError::Transport("archive read"))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|_| HubError::Transport("archive seek"))?;
    let mut patch_attempts = 0_u32;
    while offset < file_size {
        let mut chunk = Vec::new();
        let read = (&file)
            .take(CHUNK_SIZE as u64)
            .read_to_end(&mut chunk)
            .map_err(|_| HubError::Transport("archive read"))?;
        if read == 0 {
            return Err(HubError::Protocol("archive shrank during upload").into());
        }
        let response = match send_tus(
            client,
            Method::PATCH,
            &upload_url,
            &[
                ("Upload-Offset".into(), offset.to_string()),
                (
                    "Content-Type".into(),
                    "application/offset+octet-stream".into(),
                ),
            ],
            chunk,
        ) {
            Ok(response) => response,
            Err(UploadError::Hub(HubError::Transport(stage))) => {
                // Re-HEAD to re-sync the authoritative offset, at most
                // UPLOAD_MAX_ATTEMPTS per chunk.
                patch_attempts += 1;
                if patch_attempts >= UPLOAD_MAX_ATTEMPTS {
                    return Err(HubError::Transport(stage).into());
                }
                client
                    .transport
                    .retry_delay(client.retry_backoff(patch_attempts - 1, None));
                let head = send_tus(client, Method::HEAD, &upload_url, &[], Vec::new())?;
                if !(200..=299).contains(&head.status) {
                    return Err(HubError::Http(head.status).into());
                }
                offset = read_resume_offset(&head, file_size)?;
                file.seek(SeekFrom::Start(offset))
                    .map_err(|_| HubError::Transport("archive seek"))?;
                continue;
            }
            Err(error) => return Err(error),
        };
        if is_already_exists(&response) {
            // The object landed concurrently; the upload ends as a skip.
            let _ = std::fs::remove_file(sidecar);
            return Ok(TusOutcome::AlreadyExists);
        }
        if !(200..=299).contains(&response.status) {
            return Err(HubError::Http(response.status).into());
        }
        // Strictness divergence (ii): a PATCH lacking Upload-Offset is a
        // protocol error; the oracle assumes the whole chunk landed.
        let next_offset = read_upload_offset(&response)?;
        if next_offset <= offset {
            return Err(HubError::Protocol("TUS upload did not advance Upload-Offset").into());
        }
        if next_offset > offset + read as u64 {
            return Err(
                HubError::Protocol("TUS Upload-Offset advanced past the sent chunk").into(),
            );
        }
        offset = next_offset;
        file.seek(SeekFrom::Start(offset))
            .map_err(|_| HubError::Transport("archive seek"))?;
        patch_attempts = 0;
    }

    let _ = std::fs::remove_file(sidecar);
    Ok(TusOutcome::Uploaded)
}

/// Uploads `file_path` to `results/{remote_path}` via the TUS resumable
/// endpoint, resuming from the `.tus-url` sidecar when it names a live upload
/// (oracle `upload_resumable_file`): four trials, bounded exponential backoff,
/// and the cached bearer dropped between trials (the `reset_client()`
/// analogue).
pub fn upload_resumable<T: HubTransport>(
    client: &HubClient<T>,
    file_path: &Path,
    remote_path: &str,
    content_type: &str,
    sidecar: &Path,
) -> Result<TusOutcome, UploadError> {
    for attempt in 0..UPLOAD_MAX_ATTEMPTS {
        match upload_once(client, file_path, remote_path, content_type, sidecar) {
            // The oracle's retryable set is transport-level only: HTTP
            // statuses and protocol violations fail the upload immediately.
            Err(error @ UploadError::Hub(HubError::Transport(_))) => {
                if attempt + 1 >= UPLOAD_MAX_ATTEMPTS {
                    return Err(error);
                }
                let delay = client.retry_backoff(attempt, None);
                tracing::info!(
                    remote_path,
                    attempt = attempt + 1,
                    max_attempts = UPLOAD_MAX_ATTEMPTS,
                    backoff_ms = delay.as_millis(),
                    "hub resumable upload retrying"
                );
                client.clear_bearer();
                client.transport.retry_delay(delay);
            }
            result => return result,
        }
    }
    Err(HubError::Protocol("tus retry state exhausted").into())
}

/// The multipart body for the small-object endpoint (storage3 2.28.2): a
/// single `file` field named with the object's last path segment. The pinned
/// no-options call sends no form fields — the `cacheControl` field is emitted
/// only when the caller passes an explicit `cache-control` file option. The
/// boundary is deterministic and extended until it cannot collide with the
/// payload.
fn multipart_body(remote_path: &str, bytes: &[u8], content_type: &str) -> (String, Vec<u8>) {
    let filename = remote_path.rsplit('/').next().unwrap_or(remote_path);
    let mut boundary = "----aiperf-hub-upload-boundary".to_owned();
    while bytes
        .windows(boundary.len())
        .any(|window| window == boundary.as_bytes())
    {
        boundary.push('x');
    }
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (boundary, body)
}

/// Downloads one object from the `results` bucket: the authenticated object
/// GET `storage/v1/object/authenticated/results/{path}` (oracle, via storage3
/// 2.28.2), used by the opt-in byte-level archive verification
/// (`--verify-archives`).
/// Retried four times on transport failures with the bearer cache dropped
/// between trials (the oracle's `DOWNLOAD_MAX_ATTEMPTS` and retryable set);
/// HTTP statuses fail immediately.
pub fn download_object<T: HubTransport>(
    client: &HubClient<T>,
    remote_path: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, UploadError> {
    if remote_path
        .split('/')
        .any(|part| part.is_empty() || part == "." || part == "..")
        || remote_path.contains('\\')
    {
        return Err(HubError::Protocol("unsafe storage object path").into());
    }
    let mut url = client
        .config
        .packages
        .url
        .join("storage/v1/object/authenticated/results/")
        .map_err(|_| HubError::Protocol("storage service URL"))?;
    url.path_segments_mut()
        .map_err(|_| HubError::Protocol("storage URL cannot hold a path"))?
        .pop_if_empty()
        .extend(remote_path.split('/'));
    for attempt in 0..UPLOAD_MAX_ATTEMPTS {
        let token = match client.token()? {
            Some(token) if !token.is_empty() => token,
            _ => return Err(AuthError::NotAuthenticated.into()),
        };
        let result = client.transport.send(HubRequest {
            method: Method::GET,
            url: url.clone(),
            headers: vec![
                (
                    "apikey".into(),
                    client.config.packages.publishable_key.clone(),
                ),
                ("Authorization".into(), format!("Bearer {token}")),
            ],
            body: Vec::new(),
            max_bytes,
            timeout: TUS_TIMEOUT,
        });
        match result {
            Ok(response) if (200..=299).contains(&response.status) => {
                return Ok(response.body);
            }
            Ok(response) => return Err(HubError::Http(response.status).into()),
            Err(error @ HubError::Transport(_)) => {
                if attempt + 1 >= UPLOAD_MAX_ATTEMPTS {
                    return Err(error.into());
                }
                let delay = client.retry_backoff(attempt, None);
                tracing::info!(
                    remote_path,
                    attempt = attempt + 1,
                    max_attempts = UPLOAD_MAX_ATTEMPTS,
                    backoff_ms = delay.as_millis(),
                    "hub object download retrying"
                );
                client.clear_bearer();
                client.transport.retry_delay(delay);
            }
            Err(error) => return Err(error.into()),
        }
    }
    Err(HubError::Protocol("object download retry state exhausted").into())
}

/// Uploads a small object to `results/{remote_path}` through the storage
/// multipart endpoint (oracle, via storage3 2.28.2): `x-upsert: false` is sent
/// explicitly so an existing object fails 409/"already exists" and is treated
/// as a success-skip. The content type is the storage3 default for this path —
/// the oracle's small upload never overrides it (`upload_large_file` routes
/// the caller's content type only to TUS). Retried four times on transport
/// failures with the bearer cache dropped between trials.
pub fn upload_small_object<T: HubTransport>(
    client: &HubClient<T>,
    remote_path: &str,
    bytes: &[u8],
) -> Result<SmallUploadOutcome, UploadError> {
    if remote_path
        .split('/')
        .any(|part| part.is_empty() || part == "." || part == "..")
        || remote_path.contains('\\')
    {
        return Err(HubError::Protocol("unsafe storage object path").into());
    }
    let mut url = client
        .config
        .packages
        .url
        .join("storage/v1/object/results/")
        .map_err(|_| HubError::Protocol("storage service URL"))?;
    url.path_segments_mut()
        .map_err(|_| HubError::Protocol("storage URL cannot hold a path"))?
        .pop_if_empty()
        .extend(remote_path.split('/'));
    // storage3 DEFAULT_FILE_OPTIONS: the default
    // content-type on this path, the bare `cache-control: 3600` default
    // header, and x-upsert: false kept on POST.
    let (boundary, body) = multipart_body(remote_path, bytes, "text/plain;charset=UTF-8");
    for attempt in 0..UPLOAD_MAX_ATTEMPTS {
        let token = match client.token()? {
            Some(token) if !token.is_empty() => token,
            _ => return Err(AuthError::NotAuthenticated.into()),
        };
        let result = client.transport.send(HubRequest {
            method: Method::POST,
            url: url.clone(),
            headers: vec![
                (
                    "apikey".into(),
                    client.config.packages.publishable_key.clone(),
                ),
                ("Authorization".into(), format!("Bearer {token}")),
                (
                    "Content-Type".into(),
                    format!("multipart/form-data; boundary={boundary}"),
                ),
                // The no-options call sends the default verbatim:
                // `cache-control: 3600`. The `max-age=` rewrite fires only
                // with an explicit cache-control file option (the `:166`
                // fold is the signed-upload path).
                ("cache-control".into(), "3600".into()),
                ("x-upsert".into(), "false".into()),
            ],
            body: body.clone(),
            max_bytes: TUS_RESPONSE_BYTES,
            timeout: TUS_TIMEOUT,
        });
        match result {
            Ok(response) if (200..=299).contains(&response.status) => {
                return Ok(SmallUploadOutcome::Stored);
            }
            Ok(response) if is_already_exists(&response) => {
                return Ok(SmallUploadOutcome::AlreadyExists);
            }
            Ok(response) => return Err(HubError::Http(response.status).into()),
            Err(error @ HubError::Transport(_)) => {
                if attempt + 1 >= UPLOAD_MAX_ATTEMPTS {
                    return Err(error.into());
                }
                let delay = client.retry_backoff(attempt, None);
                tracing::info!(
                    remote_path,
                    attempt = attempt + 1,
                    max_attempts = UPLOAD_MAX_ATTEMPTS,
                    backoff_ms = delay.as_millis(),
                    "hub small upload retrying"
                );
                client.clear_bearer();
                client.transport.retry_delay(delay);
            }
            Err(error) => return Err(error.into()),
        }
    }
    Err(HubError::Protocol("small upload retry state exhausted").into())
}
