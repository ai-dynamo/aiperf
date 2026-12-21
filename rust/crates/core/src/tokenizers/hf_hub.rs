// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HuggingFace Hub tokenizer download.
//!
//! [`crate::tokenizers::huggingface::HuggingFaceTokenizer`] loads from a local directory
//! but does not fetch; this fills that gap with the `hf-hub` client (ureq 3
//! backend, Rustls TLS) — no reqwest, no native-tls. The `hf-hub` pin must
//! stay on the ureq 3 line: it sends correct-case `Basic` in
//! `Proxy-Authorization`, where ureq 2.x sent lowercase `basic` and strict
//! proxies answered HTTP 407. Gives retry/backoff, xet-CDN `302`, shared
//! `~/.cache/huggingface` reuse, and `HF_HOME`/`HF_ENDPOINT` handling. The
//! bearer token is resolved through `crate::hf_credentials`, the one owner of
//! `huggingface_hub.get_token`'s precedence, so a user authenticated only
//! through `HUGGING_FACE_HUB_TOKEN` or `hf auth login` reaches gated
//! repositories exactly as the oracle does.
//!
//! File selection excludes weights, images, and non-tokenizer repository files;
//! cache resolution returns the directory containing the tokenizer artifacts.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use hf_hub::api::sync::{Api, ApiBuilder};
use hf_hub::{Repo, RepoType};

#[cfg(test)]
use super::hf_paths::{SnapshotRevisionPolicy, is_local_tokenizer_path, snapshot_in_cache};
use super::hf_paths::{
    hugging_face_hub_cache, is_downloadable_tokenizer_file, offline_snapshot_in_cache,
    validate_repository_id,
};
#[cfg(test)]
use super::is_hugging_face_repository_id;
use crate::model::exchange::TokenizerError;
use crate::model::exchange::TokenizerResult;

/// Bounded automatic retry, with exponential backoff, for a failed file body
/// download. `hf-hub` resumes from the bytes already on disk and does not
/// discriminate by failure kind.
const DOWNLOAD_RETRIES: usize = 3;

/// The bearer token applied to the hub client.
///
/// `hf-hub`'s `from_env` reads only the on-disk token file, so the full
/// `huggingface_hub.get_token` precedence is resolved once, here, and applied
/// explicitly.
fn hub_token() -> Option<String> {
    crate::hf_credentials::resolve_hf_token()
}

/// Render a hub failure without ever echoing credential material.
///
/// `hf-hub` errors carry request context; replacing the resolved token keeps a
/// future error variant that starts including header material from leaking it.
fn hub_error_detail(error: &dyn std::fmt::Display, token: Option<&str>) -> String {
    let rendered = error.to_string();
    match token {
        Some(token) if !token.is_empty() => rendered.replace(token, "<redacted>"),
        _ => rendered,
    }
}

/// Build a hub client from the ambient environment plus the resolved token.
///
/// Returns the token alongside the client so callers can redact it from any
/// diagnostic they build from a hub error.
fn build_api() -> TokenizerResult<(Api, Option<String>)> {
    let token = hub_token();
    let mut builder = ApiBuilder::from_env().with_retries(DOWNLOAD_RETRIES);
    if let Some(cache) = hugging_face_hub_cache() {
        builder = builder.with_cache_dir(cache);
    }
    // Always set the token, including `None`, so the resolved precedence is
    // authoritative over `from_env`'s token-file-only read.
    builder = builder.with_token(token.clone());
    match builder.build() {
        Ok(api) => Ok((api, token)),
        Err(error) => Err(TokenizerError::Load(format!(
            "configuring Hugging Face hub: {}",
            hub_error_detail(&error, token.as_deref())
        ))),
    }
}

/// Maximum time a lock file can exist before it is considered stale.
/// A downloader that crashes mid-transfer leaves its lock behind; this timeout
/// lets a peer detect and ignore a stale lock rather than waiting forever.
const LOCK_STALE_TIMEOUT_MS: u64 = 300_000; // 5 minutes

/// Refresh a live owner's retained lock inode far more often than the stale
/// threshold. The stop channel makes guard drop immediate between refreshes.
const LOCK_HEARTBEAT_INTERVAL_MS: u64 = 1_000;

/// How long a waiting peer sleeps between checking the done marker.
const LOCK_POLL_INTERVAL_MS: u64 = 500;

/// Bounded fallback timeout: a peer that waits this long for another process
/// to acquire the tokenizer falls back to downloading concurrently, logging
/// at `warn!` rather than deadlocking the run.
const LOCK_WAIT_TIMEOUT_MS: u64 = 120_000; // 2 minutes

/// Sanitize a repository name for use as a lock-file basename, replacing
/// characters that are unsafe or ambiguous on a filesystem.
fn lock_name(repository: &str) -> String {
    repository.replace('/', "--")
}

/// Derive the lock directory path within the HF cache.
fn lock_directory() -> PathBuf {
    let cache = std::env::var_os("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").unwrap_or_default();
            PathBuf::from(home).join(".cache").join("huggingface")
        });
    cache.join("aiperf-tokenizer-locks")
}

fn lock_path(repository: &str) -> PathBuf {
    lock_directory().join(format!("{}.lock", lock_name(repository)))
}

fn lock_open_options() -> std::fs::OpenOptions {
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        // READ | WRITE | DELETE: identity-checked cleanup can unlink while the
        // retained descriptors needed for that comparison are still open.
        options.share_mode(0x0001 | 0x0002 | 0x0004);
    }
    options
}

fn open_lock_file(path: &Path) -> std::io::Result<std::fs::File> {
    lock_open_options().open(path)
}

/// Unlink only the stale inode that was inspected, never a replacement that
/// happened to acquire the same pathname between the staleness check and unlink.
fn remove_lock_if_same(expected: &std::fs::File, path: &Path) -> bool {
    let Ok(current) = open_lock_file(path) else {
        return false;
    };
    let same = crate::fsio::results_root::same_identity(expected, &current).is_ok_and(|same| same);
    drop(current);
    same && std::fs::remove_file(path).is_ok()
}

/// Trial to acquire the per-repository advisory lock with atomic `create_new`.
/// A stale entry is retried once after identity-checked removal; recursion and
/// unbounded retry are avoided under a continuously contended pathname.
fn try_acquire_lock(repository: &str) -> TokenizerResult<Option<LockGuard>> {
    let dir = lock_directory();
    std::fs::create_dir_all(&dir).map_err(|error| {
        TokenizerError::Load(format!(
            "creating tokenizer lock directory {}: {error}",
            dir.display()
        ))
    })?;
    let lock_path = lock_path(repository);
    for _ in 0..2 {
        match lock_open_options().create_new(true).open(&lock_path) {
            Ok(file) => {
                return Ok(Some(LockGuard {
                    path: lock_path,
                    file: Arc::new(file),
                    heartbeat: None,
                }));
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let Ok(existing) = open_lock_file(&lock_path) else {
                    continue;
                };
                let is_stale = existing
                    .metadata()
                    .ok()
                    .and_then(|metadata| metadata.modified().ok())
                    .and_then(|modified| modified.elapsed().ok())
                    .is_some_and(|elapsed| elapsed > Duration::from_millis(LOCK_STALE_TIMEOUT_MS));
                if is_stale && remove_lock_if_same(&existing, &lock_path) {
                    continue;
                }
                return Ok(None);
            }
            Err(error) => {
                return Err(TokenizerError::Load(format!(
                    "creating tokenizer lock file {}: {error}",
                    lock_path.display()
                )));
            }
        }
    }
    Ok(None)
}

struct LockHeartbeat {
    stop: std::sync::mpsc::Sender<()>,
    worker: std::thread::JoinHandle<()>,
}

/// Owns one created lock inode. A live download refreshes that inode, and drop
/// removes it only if the pathname still identifies the same file.
struct LockGuard {
    path: PathBuf,
    file: Arc<std::fs::File>,
    heartbeat: Option<LockHeartbeat>,
}

impl LockGuard {
    fn with_heartbeat(mut self) -> Self {
        let file = self.file.clone();
        let path = self.path.clone();
        let (stop, stopped) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                stopped.recv_timeout(Duration::from_millis(LOCK_HEARTBEAT_INTERVAL_MS))
            {
                if let Err(error) = file.set_modified(SystemTime::now()) {
                    tracing::warn!(
                        lock_path = %path.display(),
                        %error,
                        "could not refresh the active tokenizer download lock"
                    );
                    break;
                }
            }
        });
        self.heartbeat = Some(LockHeartbeat { stop, worker });
        self
    }
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        if let Some(heartbeat) = self.heartbeat.take() {
            let _ = heartbeat.stop.send(());
            let _ = heartbeat.worker.join();
        }
        let Ok(current) = open_lock_file(&self.path) else {
            return;
        };
        if crate::fsio::results_root::same_identity(&self.file, &current).is_ok_and(|same| same) {
            drop(current);
            std::fs::remove_file(&self.path).ok();
        }
    }
}

/// Whether a flattened hf-hub download failure is a definite origin answer.
///
/// `download_blocking` flattens every `hf_hub` failure into a string, so the
/// class has to be recovered from the text. A definite answer — the repository,
/// ref or authorization actually changed — must not serve the stale snapshot:
/// the sibling lane keeps exactly this class fatal
/// (`online_tokenizer::metadata_failure_allows_cached_fallback`). A
/// misclassification here only removes the fallback, so it fails closed.
fn is_definite_origin_refusal(error: &TokenizerError) -> bool {
    let TokenizerError::Load(message) = error else {
        return false;
    };
    let lower = message.to_lowercase();
    [
        "404",
        "403",
        "401",
        "unauthorized",
        "forbidden",
        "contains no downloadable files",
        "no tokenizer files found",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Blocking body: acquire the per-repo lock or wait for a peer, then run
/// `download` to revalidate the mutable `main` ref.
///
/// A prior done marker is a fallback and a publication record, never proof that
/// `main` is current. The lock holder retains its intact fallback in memory,
/// withdraws the marker while refreshing, and publishes the newly resolved
/// directory only after success. Waiters adopt only after the holder releases
/// its lock, so they cannot mistake the previous marker for a finished refresh.
fn download_with_lock_parameterized_inner(
    repository: &str,
    download: impl FnOnce() -> TokenizerResult<PathBuf>,
    wait_timeout_ms: u64,
    poll_interval_ms: u64,
    allow_cached_fallback: bool,
    on_wait: impl FnOnce(),
) -> TokenizerResult<PathBuf> {
    let marker_path = lock_directory().join(format!("{}.done", lock_name(repository)));
    let lock_path = lock_path(repository);
    let mut waited = Duration::ZERO;
    match try_acquire_lock(repository)? {
        Some(acquired) => {
            let _guard = acquired.with_heartbeat();
            let cached_fallback = adoptable_directory(&marker_path);
            let previous_marker = cached_fallback
                .as_ref()
                .and_then(|_| std::fs::read_to_string(&marker_path).ok());
            // Peers must not adopt the old commit while this holder resolves
            // the ref. The old contents remain available for disclosed fallback.
            std::fs::remove_file(&marker_path).ok();
            match download() {
                Ok(result) => {
                    publish_done_marker(&marker_path, &done_marker_contents(&result));
                    Ok(result)
                }
                Err(error) => {
                    if let Some(directory) = cached_fallback
                        && allow_cached_fallback
                        && !is_definite_origin_refusal(&error)
                    {
                        if let Some(contents) = previous_marker {
                            publish_done_marker(&marker_path, &contents);
                        }
                        tracing::warn!(
                            repository,
                            cache_path = %directory.display(),
                            error = %error,
                            "could not refresh the mutable tokenizer revision; using the last \
                             complete cached snapshot, which may be stale"
                        );
                        return Ok(directory);
                    }
                    Err(error)
                }
            }
        }
        None => {
            let deadline = Instant::now() + Duration::from_millis(wait_timeout_ms);
            let mut on_wait = Some(on_wait);
            while Instant::now() < deadline {
                if !lock_path.exists() && marker_path.exists() {
                    if let Some(directory) = adoptable_directory(&marker_path) {
                        return Ok(directory);
                    }
                    // A malformed marker without a live owner cannot become
                    // valid; this caller owns its recovery download.
                    return download();
                }
                if let Some(observe) = on_wait.take() {
                    observe();
                }
                std::thread::sleep(Duration::from_millis(poll_interval_ms));
                waited += Duration::from_millis(poll_interval_ms);
            }
            tracing::warn!(
                repository,
                waited_ms = waited.as_millis(),
                "tokenizer lock wait timed out; falling back to concurrent download"
            );
            download()
        }
    }
}

/// Public so integration tests can inject a mock download closure and verify
/// acquisition-count assertions with short timeouts. Mock failures do not adopt
/// a stale snapshot; production opts into that disclosed degradation explicitly.
/// `on_wait` observes the first completed marker check that elects to wait, so
/// tests release a holder only after a real peer has entered its polling loop.
pub fn download_with_lock_parameterized(
    repository: &str,
    download: impl FnOnce() -> TokenizerResult<PathBuf>,
    wait_timeout_ms: u64,
    poll_interval_ms: u64,
    on_wait: impl FnOnce(),
) -> TokenizerResult<PathBuf> {
    download_with_lock_parameterized_inner(
        repository,
        download,
        wait_timeout_ms,
        poll_interval_ms,
        false,
        on_wait,
    )
}

/// Publish a complete marker atomically so a polling waiter never reads a
/// partially written path or version line.
fn publish_done_marker(marker_path: &Path, contents: &str) {
    let staging_path = marker_path.with_extension("staging");
    if let Ok(mut file) = std::fs::File::create(&staging_path) {
        use std::io::Write;
        if write!(file, "{contents}").is_ok() {
            std::fs::rename(&staging_path, marker_path).ok();
        }
    }
}

/// Serialize a versioned cache-adoption marker: the `v2` tag, whether a
/// `config.json` is required (present after the cold download; a genuinely
/// absent tokenizer-only config remains adoptable), and the directory.
/// Markers without the `v2` tag are deliberately invalid, so one forces a
/// cold acquisition.
fn done_marker_contents(directory: &Path) -> String {
    let config = if directory.join("config.json").is_file() {
        "required"
    } else {
        "absent"
    };
    format!("v2 {config} {}\n", directory.display())
}

/// The directory a versioned done marker names, when its required config is
/// present and every selected artifact still matches its cache digest.
fn adoptable_directory(marker_path: &Path) -> Option<PathBuf> {
    let contents = std::fs::read_to_string(marker_path).ok()?;
    let mut fields = contents.trim().splitn(3, ' ');
    if fields.next()? != "v2" {
        return None;
    }
    let config_required = match fields.next()? {
        "required" => true,
        "absent" => false,
        _ => return None,
    };
    let directory = PathBuf::from(fields.next()?);
    if !directory.is_dir()
        || (config_required && !directory.join("config.json").is_file())
        || !directory_is_intact(&directory)
    {
        return None;
    }
    Some(directory)
}

/// Whether every tokenizer artifact in `directory` still matches its cache
/// digest.
///
/// Only the entries [`is_downloadable_tokenizer_file`] selects, plus the
/// semantics-bearing `config.json`, are AIPerf's to verify. A shared HF cache
/// snapshot can hold co-resident weight files and other non-tokenizer artifacts
/// that this process did not download: hashing them would be an unbounded
/// per-run cost, and a truncated co-resident weight would be misreported as a
/// tokenizer failure and force a needless re-download. An entry with no digest
/// name (`hf-hub`'s Windows rename fallback) is unverifiable and does not count
/// as a failure, matching [`verify_or_repair`].
fn directory_is_intact(directory: &Path) -> bool {
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(directory = %directory.display(), %error, "failed to list cached tokenizer directory");
            }
            return false;
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                tracing::warn!(directory = %directory.display(), %error, "failed to read cached tokenizer directory entry");
                // An unreadable entry cannot prove cache integrity; force the
                // existing repair path rather than adopting a partial check.
                return false;
            }
        };
        let path = entry.path();
        let Some(name) = path.file_name().and_then(std::ffi::OsStr::to_str) else {
            return false;
        };
        if !is_downloadable_tokenizer_file(name) && name != "config.json" {
            continue;
        }
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            return false;
        };
        if metadata.is_dir() {
            continue;
        }
        if crate::hf_cache::verify_cached_blob(&path).is_err() {
            tracing::warn!(
                path = %path.display(),
                "a cached Hugging Face tokenizer file is truncated or corrupt; re-downloading"
            );
            return false;
        }
    }
    true
}

fn download_with_lock(repository: &str) -> TokenizerResult<PathBuf> {
    download_with_lock_parameterized_inner(
        repository,
        || download_blocking(repository),
        LOCK_WAIT_TIMEOUT_MS,
        LOCK_POLL_INTERVAL_MS,
        true,
        || {},
    )
}

/// Download `repository`'s tokenizer files into the standard HuggingFace cache and
/// return the snapshot directory for [`crate::tokenizers::huggingface::HuggingFaceTokenizer::from_directory`].
///
/// `hf-hub` revalidates `main`, then acquires the returned immutable commit;
/// explicitly pinned non-`main` acquisition stays on the HTTP fetcher seam (the
/// runtime engine's `NativeOnlineTokenizerSourceResolver`). A free function so a
/// distribution can wrap or replace it while the tokenizer type stays
/// download-mechanism agnostic.
pub async fn download_hugging_face_tokenizer(repository: &str) -> TokenizerResult<PathBuf> {
    // Validate before either network acquisition or cached-marker adoption.
    validate_repository_id(repository)?;
    let repository = repository.to_string();
    tokio::task::spawn_blocking(move || download_with_lock(&repository))
        .await
        .map_err(|error| {
            TokenizerError::Load(format!(
                "Hugging Face tokenizer download task failed: {error}"
            ))
        })?
}

/// Run the required model-config acquisition only when the repository
/// advertised one. Keeping the policy separate from the Hub client makes the
/// fail-closed transfer/integrity branch deterministic to test.
fn download_advertised_model_config(
    advertised: bool,
    download: impl FnOnce() -> TokenizerResult<()>,
) -> TokenizerResult<()> {
    if advertised {
        download()?;
    }
    Ok(())
}

/// The commit the standard Hub cache currently records for `main`, used only
/// to make a moved-ref refresh visible. Cache validity is established by the
/// fresh metadata response and per-artifact integrity checks, not this value.
fn cached_main_commit(repository: &str) -> Option<String> {
    let cache = hugging_face_hub_cache()?;
    let snapshot = offline_snapshot_in_cache(&cache, repository, "main").ok()?;
    snapshot.file_name()?.to_str().map(str::to_owned)
}

/// Preserve the standard mutable-ref pointer after downloading through a
/// commit-pinned `ApiRepo`: `hf-hub` otherwise writes only `refs/<commit>`, and
/// its own cache-first `main` lookup plus AIPerf's offline loader would miss.
fn record_main_commit(repository: &str, commit: &str) -> TokenizerResult<()> {
    let cache = hugging_face_hub_cache().ok_or_else(|| {
        TokenizerError::Load("no Hugging Face cache directory is configured".into())
    })?;
    hf_hub::Cache::new(cache)
        .model(repository.to_owned())
        .create_ref(commit)
        .map_err(|error| {
            TokenizerError::Load(format!(
                "recording the resolved main revision for model {repository:?}: {error}"
            ))
        })
}

/// Blocking `hf-hub` download body, run on a `spawn_blocking` worker.
fn download_blocking(repository: &str) -> TokenizerResult<PathBuf> {
    validate_repository_id(repository)?;
    let (api, token) = build_api()?;
    let main_repo = api.model(repository.to_string());

    let info = main_repo.info().map_err(|error| {
        TokenizerError::Load(format!(
            "Failed to fetch model {repository:?} from Hugging Face: {}. \
             Is this a valid Hugging Face ID?",
            hub_error_detail(&error, token.as_deref())
        ))
    })?;
    if info.sha.len() != 40 || !info.sha.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(TokenizerError::Load(format!(
            "Hugging Face returned invalid tokenizer commit {:?} for model {repository:?}",
            info.sha
        )));
    }
    let previous_commit = cached_main_commit(repository);
    if previous_commit.as_deref() != Some(info.sha.as_str()) {
        tracing::info!(
            repository,
            previous_commit = previous_commit.as_deref().unwrap_or("uncached"),
            resolved_commit = %info.sha,
            "Hugging Face tokenizer main resolved; refreshing its commit-keyed artifacts"
        );
    }
    // `hf-hub`'s `get` is cache-first. Pin it to the SHA returned by the fresh
    // info call so a moved main cannot keep selecting the old refs/main entry;
    // an unchanged SHA still reuses every complete artifact without a download.
    let repo = api.repo(Repo::with_revision(
        repository.to_string(),
        RepoType::Model,
        info.sha.clone(),
    ));
    if info.siblings.is_empty() {
        return Err(TokenizerError::Load(format!(
            "Model {repository:?} exists but contains no downloadable files."
        )));
    }

    let has_model_config = info
        .siblings
        .iter()
        .any(|sibling| sibling.rfilename == "config.json");

    let tokenizer_files: Vec<&str> = info
        .siblings
        .iter()
        .map(|sibling| sibling.rfilename.as_str())
        .filter(|filename| is_downloadable_tokenizer_file(filename))
        .collect();
    if tokenizer_files.is_empty() {
        return Err(TokenizerError::Load(format!(
            "No tokenizer files found for model {repository:?}."
        )));
    }

    let mut cache_dir = None;
    for filename in tokenizer_files {
        let path = repo.get(filename).map_err(|error| {
            TokenizerError::Load(format!(
                "Failed to download tokenizer file {filename:?} from model {repository:?}: {}",
                hub_error_detail(&error, token.as_deref())
            ))
        })?;
        let path = verify_or_repair(&repo, repository, filename, path, token.as_deref())?;
        if cache_dir.is_none() {
            cache_dir = path.parent().map(Path::to_path_buf);
        }
    }

    // `config.json`'s model_type selects the tokenizer class pipeline. If the
    // repository advertises it, a transfer or integrity failure must not fall
    // back to a different token stream. Tokenizer-only repositories genuinely
    // lacking the file remain supported. Generation config is best-effort EOS
    // enrichment. Exact names prevent nested configs from shadowing cache_dir.
    download_advertised_model_config(has_model_config, || {
        let path = repo.get("config.json").map_err(|error| {
            TokenizerError::Load(format!(
                "Failed to download tokenizer model config from model {repository:?}: {}",
                hub_error_detail(&error, token.as_deref())
            ))
        })?;
        verify_or_repair(&repo, repository, "config.json", path, token.as_deref())?;
        Ok(())
    })?;
    let _ = repo.get("generation_config.json");

    match cache_dir {
        Some(directory) => {
            let directory = resolve_model_cache_dir(&directory, repository);
            record_main_commit(repository, &info.sha)?;
            Ok(directory)
        }
        None => Err(TokenizerError::Load(format!(
            "Invalid Hugging Face cache path for model {repository:?}"
        ))),
    }
}

/// Verify one cached tokenizer file against the digest its cache entry names,
/// re-downloading it once when it is truncated or corrupt.
///
/// `hf-hub`'s cache-first `get` never revalidates, and its transfer renames a
/// short download into place without checking the length
/// (`api/sync.rs`). A partial `merges.txt` would otherwise
/// load as a smaller merge table with no error, silently changing every token
/// count. The cache names each blob by its content digest, so the check needs no
/// network access. An entry with no digest name — `hf-hub`'s Windows rename
/// fallback — is unverifiable and served as before.
fn verify_or_repair(
    repo: &hf_hub::api::sync::ApiRepo,
    repository: &str,
    filename: &str,
    path: PathBuf,
    token: Option<&str>,
) -> TokenizerResult<PathBuf> {
    let failure = |error: crate::hf_cache::HfCacheError| {
        TokenizerError::Load(format!(
            "Failed to verify tokenizer file {filename:?} from model {repository:?}: {error}"
        ))
    };
    match crate::hf_cache::verify_cached_blob(&path) {
        Ok(_) => Ok(path),
        Err(first) => {
            tracing::warn!(
                repository,
                filename,
                cache_path = %path.display(),
                %first,
                "the cached Hugging Face tokenizer file is truncated or corrupt; re-downloading it once"
            );
            let repaired = repo.download(filename).map_err(|error| {
                TokenizerError::Load(format!(
                    "Failed to re-download the truncated tokenizer file {filename:?} from model \
                     {repository:?}: {}",
                    hub_error_detail(&error, token)
                ))
            })?;
            crate::hf_cache::verify_cached_blob(&repaired).map_err(failure)?;
            Ok(repaired)
        }
    }
}

/// Resolve the model directory that directly contains the tokenizer files.
///
/// Handles the `original/` weights subfolder and the `models--org--name/snapshots`
/// cache layout so the returned path is the one holding `tokenizer.json`.
fn resolve_model_cache_dir(path: &Path, model_name: &str) -> PathBuf {
    if let Some(parent) = path.parent()
        && path.file_name().is_some_and(|folder| folder == "original")
    {
        return parent.to_path_buf();
    }

    let model_parts: Vec<&str> = model_name.split('/').collect();
    if model_parts.len() >= 2 {
        let expected_pattern = format!(
            "models--{}--{}",
            model_parts[0].replace('-', "--"),
            model_parts[1].replace('-', "--")
        );

        if path.to_string_lossy().contains(&expected_pattern) {
            return path.to_path_buf();
        }

        if path.join("tokenizer.json").exists() || path.join("tokenizer_config.json").exists() {
            return path.to_path_buf();
        }

        let mut current = path.to_path_buf();
        while let Some(parent) = current.parent() {
            if parent.to_string_lossy().contains(&expected_pattern) {
                let snapshots_dir = parent.join("snapshots");
                if snapshots_dir.is_dir() {
                    match std::fs::read_dir(&snapshots_dir) {
                        Ok(entries) => {
                            for entry in entries {
                                let entry = match entry {
                                    Ok(entry) => entry,
                                    Err(error) => {
                                        tracing::warn!(directory = %snapshots_dir.display(), %error, "failed to read cached tokenizer snapshot entry");
                                        continue;
                                    }
                                };
                                let snapshot_path = entry.path();
                                if snapshot_path.is_dir()
                                    && (snapshot_path.join("tokenizer.json").exists()
                                        || snapshot_path.join("tokenizer_config.json").exists())
                                {
                                    return snapshot_path;
                                }
                            }
                        }
                        Err(error) => {
                            if error.kind() != std::io::ErrorKind::NotFound {
                                tracing::warn!(directory = %snapshots_dir.display(), %error, "failed to list cached tokenizer snapshots");
                            }
                        }
                    }
                }
                return parent.to_path_buf();
            }
            current = parent.to_path_buf();
        }
    }

    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn a_definite_origin_answer_never_serves_the_stale_snapshot() {
        // Definite answers: the repository, ref or authorization changed, so the
        // cached vocabulary must not be used.
        for message in [
            "Failed to fetch model: request error: http status: 404",
            "Failed to fetch model: request error: http status: 403",
            "Failed to fetch model: request error: http status: 401",
            "Model \"acme/widgets\" exists but contains no downloadable files.",
            "No tokenizer files found for model \"acme/widgets\".",
            "Unauthorized",
        ] {
            assert!(
                is_definite_origin_refusal(&TokenizerError::Load(message.to_owned())),
                "{message}"
            );
        }

        // Transient conditions keep the disclosed fallback.
        for message in [
            "request error: http status: 500",
            "request error: http status: 429",
            "connection reset by peer",
            "timed out",
            // ureq renders a failed DNS resolution this way; it is a transport
            // failure, not an origin answer, so the warm cache must still serve.
            "Failed to fetch model: request error: host not found",
        ] {
            assert!(
                !is_definite_origin_refusal(&TokenizerError::Load(message.to_owned())),
                "{message}"
            );
        }
    }

    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(future)
    }

    #[test]
    fn offline_snapshot_resolves_named_refs_and_commits_only_from_the_cache() {
        let cache = tempfile::tempdir().unwrap();
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let model = cache.path().join("models--org--name");
        std::fs::create_dir_all(model.join("snapshots").join(commit)).unwrap();
        std::fs::create_dir_all(model.join("refs")).unwrap();
        std::fs::write(model.join("refs").join("main"), format!("{commit}\n")).unwrap();
        let expected = model.join("snapshots").join(commit);
        assert_eq!(
            offline_snapshot_in_cache(cache.path(), "org/name", "main").unwrap(),
            expected
        );
        assert_eq!(
            offline_snapshot_in_cache(cache.path(), "org/name", commit).unwrap(),
            expected
        );
        for (repository, revision) in [
            ("org/name", "v2"),
            ("org/other", "main"),
            ("org/name", "../../escape"),
            ("../escape", "main"),
        ] {
            assert!(offline_snapshot_in_cache(cache.path(), repository, revision).is_err());
        }
        std::fs::write(model.join("refs").join("bad"), "../../x").unwrap();
        assert!(offline_snapshot_in_cache(cache.path(), "org/name", "bad").is_err());
    }

    #[test]
    fn hosted_exact_commit_bypasses_shadow_refs_but_native_remains_ref_first() {
        let cache = tempfile::tempdir().unwrap();
        let a = "a".repeat(40);
        let b = "b".repeat(40);
        let model = cache.path().join("models--org--name");
        let snapshot_a = model.join("snapshots").join(&a);
        let snapshot_b = model.join("snapshots").join(&b);
        std::fs::create_dir_all(&snapshot_a).unwrap();
        std::fs::create_dir_all(&snapshot_b).unwrap();
        std::fs::create_dir_all(model.join("refs")).unwrap();
        std::fs::write(model.join("refs").join(&a), &b).unwrap();
        std::fs::write(model.join("refs/main"), &b).unwrap();

        assert_eq!(
            offline_snapshot_in_cache(cache.path(), "org/name", &a).unwrap(),
            snapshot_a
        );
        assert_eq!(
            offline_snapshot_in_cache(cache.path(), "org/name", "main").unwrap(),
            snapshot_b
        );
        assert_eq!(
            snapshot_in_cache(
                cache.path(),
                "org/name",
                &a,
                SnapshotRevisionPolicy::RefFirst
            )
            .unwrap(),
            snapshot_b
        );
        // An exact miss cannot be rescued by a shadow ref to an existing snapshot.
        std::fs::remove_dir(&snapshot_a).unwrap();
        assert!(offline_snapshot_in_cache(cache.path(), "org/name", &a).is_err());
    }

    #[test]
    fn repository_id_shape_is_checked_before_any_network_use() {
        for valid in ["gpt2", "org/name", "org/name.v1"] {
            assert!(is_hugging_face_repository_id(valid), "{valid}");
        }
        for invalid in [
            "",
            "org//name",
            "../x",
            "./x",
            "a b",
            "a\\b",
            "a\u{0}b",
            "org/",
        ] {
            assert!(!is_hugging_face_repository_id(invalid), "{invalid:?}");
        }
    }

    #[test]
    fn rejects_adversarial_repository_ids() {
        for bad in [
            "",
            " ",
            "\t",
            ".",
            "..",
            "../etc/passwd",
            "org/../secret",
            "org//name",
            "/leading",
            "trailing/",
            "https://evil.example/repo",
            "has space",
            "line\nbreak",
            "null\0byte",
        ] {
            assert!(
                validate_repository_id(bad).is_err(),
                "should reject {bad:?}"
            );
        }
    }

    #[test]
    fn accepts_valid_repository_ids() {
        for ok in [
            "gpt2",
            "openai-community/gpt2",
            "Qwen/Qwen2.5-7B-Instruct",
            "org/name.with.dots",
        ] {
            assert!(validate_repository_id(ok).is_ok(), "should accept {ok:?}");
        }
    }

    #[test]
    fn adversarial_id_short_circuits_before_network() {
        let error = block_on(download_hugging_face_tokenizer("../etc/passwd")).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid Hugging Face repository id"),
            "msg: {error}"
        );
    }

    #[test]
    fn cache_dir_original_subfolder_climbs_one_level() {
        let dir = resolve_model_cache_dir(Path::new("/cache/x/original"), "org/name");
        assert_eq!(dir, Path::new("/cache/x"));
    }

    #[test]
    fn cache_dir_returns_path_when_pattern_present() {
        let path = Path::new("/cache/models--org--name/snapshots/abcdef");
        assert_eq!(resolve_model_cache_dir(path, "org/name"), path);
    }

    #[test]
    fn cache_dir_returns_dir_holding_tokenizer_json() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("tokenizer.json"), "{}").unwrap();
        assert_eq!(resolve_model_cache_dir(tmp.path(), "org/name"), tmp.path());
    }

    #[test]
    fn cache_dir_unchanged_for_nonmatching_or_bare_name() {
        let path = Path::new("/some/unrelated/path");
        assert_eq!(resolve_model_cache_dir(path, "org/name"), path);
        assert_eq!(resolve_model_cache_dir(path, "gpt2"), path);
    }

    #[test]
    #[ignore = "hits the Hugging Face hub"]
    fn nonexistent_repository_errors_cleanly() {
        let repo = "aiperf-nonexistent-model-xyz-000000";
        let error = block_on(download_hugging_face_tokenizer(repo)).unwrap_err();
        assert!(error.to_string().contains(repo), "msg: {error}");
    }

    #[test]
    #[ignore = "run with a cold cache and no hub reachability"]
    fn offline_cold_cache_errors() {
        let result = block_on(download_hugging_face_tokenizer(
            "aiperf-definitely-not-cached-000000",
        ));
        assert!(result.is_err());
    }

    /// The environment a token test starts from: every Hugging Face variable
    /// removed so the host's real credentials cannot leak into the assertion.
    const NO_HF_ENV: [(&str, Option<&str>); 6] = [
        ("HF_TOKEN", None),
        ("HUGGING_FACE_HUB_TOKEN", None),
        ("HF_TOKEN_PATH", None),
        ("HF_HOME", None),
        ("XDG_CACHE_HOME", None),
        ("HOME", None),
    ];

    /// Run `test` in an isolated child whose environment is `NO_HF_ENV` plus
    /// `overrides`, and return `true` in the parent.
    fn isolated(test: &str, overrides: &[(&str, Option<&str>)]) -> bool {
        let mut environment = NO_HF_ENV.to_vec();
        environment.extend_from_slice(overrides);
        aiperf_test_support::isolation::ran_in_child(test, &environment)
    }

    #[test]
    fn legacy_hugging_face_hub_token_resolves() {
        if isolated(
            concat!(module_path!(), "::legacy_hugging_face_hub_token_resolves"),
            &[("HUGGING_FACE_HUB_TOKEN", Some("hf_legacy_env_token"))],
        ) {
            return;
        }
        assert_eq!(hub_token().as_deref(), Some("hf_legacy_env_token"));
    }

    #[test]
    fn hf_token_path_names_the_token_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("token");
        std::fs::write(&path, "  hf_from_path_file \n").unwrap();
        let path = path.to_str().unwrap();
        if isolated(
            concat!(module_path!(), "::hf_token_path_names_the_token_file"),
            &[("HF_TOKEN_PATH", Some(path))],
        ) {
            return;
        }
        assert_eq!(hub_token().as_deref(), Some("hf_from_path_file"));
    }

    #[test]
    fn hub_errors_never_echo_the_token() {
        let token = "hf_supersecrettokenvalue0001";
        let rendered = hub_error_detail(
            &format!("request failed: Authorization: Bearer {token}"),
            Some(token),
        );
        assert!(!rendered.contains(token), "token leaked: {rendered}");
        assert!(rendered.contains("<redacted>"), "not redacted: {rendered}");

        // No resolved token: the diagnostic is unchanged.
        assert_eq!(hub_error_detail(&"plain failure", None), "plain failure");
        assert_eq!(
            hub_error_detail(&"plain failure", Some("")),
            "plain failure"
        );
    }

    #[test]
    fn lock_name_sanitizes_repository_id() {
        assert_eq!(lock_name("org/model"), "org--model");
        assert_eq!(lock_name("gpt2"), "gpt2");
        assert_eq!(lock_name("ns/sub/path"), "ns--sub--path");
    }

    #[test]
    fn try_acquire_lock_succeeds_on_first_call() {
        let directory = tempfile::tempdir().unwrap();
        if isolated(
            concat!(module_path!(), "::try_acquire_lock_succeeds_on_first_call"),
            &[("HF_HOME", Some(directory.path().to_str().unwrap()))],
        ) {
            return;
        }
        let repo = "aiperf-test-lock-first";
        let lock = try_acquire_lock(repo).expect("first acquire succeeds");
        assert!(lock.is_some(), "first call should acquire the lock");
        drop(lock.unwrap());
    }

    #[test]
    fn try_acquire_lock_fails_when_lock_held() {
        let directory = tempfile::tempdir().unwrap();
        if isolated(
            concat!(module_path!(), "::try_acquire_lock_fails_when_lock_held"),
            &[("HF_HOME", Some(directory.path().to_str().unwrap()))],
        ) {
            return;
        }
        let repo = "aiperf-test-lock-second";
        let first = try_acquire_lock(repo).expect("first acquire succeeds");
        assert!(first.is_some());
        let second = try_acquire_lock(repo).expect("second call does not error");
        assert!(
            second.is_none(),
            "second call should not acquire when lock held"
        );
        drop(first.unwrap());
    }

    #[test]
    fn lock_released_on_drop() {
        let directory = tempfile::tempdir().unwrap();
        if isolated(
            concat!(module_path!(), "::lock_released_on_drop"),
            &[("HF_HOME", Some(directory.path().to_str().unwrap()))],
        ) {
            return;
        }
        let repo = "aiperf-test-lock-drop";
        let lock = try_acquire_lock(repo).expect("acquire succeeds");
        assert!(lock.is_some());
        {
            drop(lock.unwrap());
        }
        // After drop, a new acquisition should succeed.
        let second = try_acquire_lock(repo).expect("re-acquire after drop succeeds");
        assert!(second.is_some());
        drop(second.unwrap());
    }

    #[test]
    fn local_tokenizer_path_matches_the_oracles_anchor_and_prefix_rules() {
        // Rooted paths are local on every platform (`Path.anchor` is truthy).
        assert!(is_local_tokenizer_path("/abs/tokenizer"));
        // A literal forward-slash `./` or `../` prefix is local on every
        // platform, and only in that spelling.
        assert!(is_local_tokenizer_path("./tok"));
        assert!(is_local_tokenizer_path("../tok"));
        assert!(!is_local_tokenizer_path(".\\tok"));
        assert!(!is_local_tokenizer_path("..\\tok"));
        // A bare name is a repository id unless a directory of that name
        // exists in the CWD.
        assert!(!is_local_tokenizer_path("org/model"));
        assert!(!is_local_tokenizer_path("tok"));
        // A drive-rooted spelling is a repository id on POSIX: the oracle's
        // `PurePosixPath("C:/models/x").anchor` is empty.
        #[cfg(not(windows))]
        assert!(!is_local_tokenizer_path("C:/models/x"));
    }

    #[test]
    fn local_tokenizer_path_accepts_an_existing_directory() {
        let directory = tempfile::tempdir().unwrap();
        let name = directory.path().to_str().unwrap();
        assert!(is_local_tokenizer_path(name));
    }

    #[cfg(windows)]
    #[test]
    fn local_tokenizer_path_accepts_windows_drive_and_unc_prefixes() {
        assert!(is_local_tokenizer_path("C:/models/x"));
        assert!(is_local_tokenizer_path("C:\\models\\x"));
        assert!(is_local_tokenizer_path("\\\\srv\\share\\x"));
    }

    /// The adoption check verifies the tokenizer artifacts this process
    /// downloaded, not every co-resident file in a shared snapshot: a truncated
    /// weight blob must not flip the directory to "not intact", while a
    /// truncated tokenizer file is still detected.
    #[cfg(unix)]
    #[test]
    fn intact_check_skips_non_tokenizer_artifacts_and_catches_a_truncated_tokenizer() {
        use sha2::{Digest, Sha256};
        let directory = tempfile::tempdir().unwrap();
        let blobs = directory.path().join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let tokenizer = b"{\"model\":{}}\n";
        let tokenizer_digest = format!("{:x}", Sha256::digest(tokenizer));
        std::fs::write(blobs.join(&tokenizer_digest), tokenizer).unwrap();
        std::os::unix::fs::symlink(
            format!("blobs/{tokenizer_digest}"),
            directory.path().join("tokenizer.json"),
        )
        .unwrap();
        // A co-resident weight file is not AIPerf's to verify; a truncated one
        // must not make the directory un-adoptable.
        std::fs::write(directory.path().join("model.safetensors"), b"truncated").unwrap();
        assert!(directory_is_intact(directory.path()));

        // A tokenizer entry whose content does not match its digest name is
        // still refused.
        let entry = directory.path().join("tokenizer.json");
        std::fs::remove_file(&entry).unwrap();
        std::os::unix::fs::symlink(format!("blobs/{tokenizer_digest}"), &entry).unwrap();
        std::fs::write(blobs.join(&tokenizer_digest), b"{\"model\":{}}").unwrap();
        assert!(!directory_is_intact(directory.path()));
    }

    #[test]
    fn advertised_config_download_failure_is_fatal_and_absence_skips_fetch() {
        let error = download_advertised_model_config(true, || {
            Err(TokenizerError::Load("injected config failure".into()))
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "injected config failure");

        download_advertised_model_config(false, || {
            panic!("a genuinely absent config must not be fetched")
        })
        .unwrap();
    }

    #[test]
    fn cache_adoption_rejects_legacy_markers_and_missing_required_config() {
        let directory = tempfile::tempdir().unwrap();
        let marker = directory.path().join("adoption.done");
        std::fs::write(&marker, format!("{}\n", directory.path().display())).unwrap();
        assert_eq!(adoptable_directory(&marker), None);

        std::fs::write(&marker, done_marker_contents(directory.path())).unwrap();
        assert_eq!(
            adoptable_directory(&marker).as_deref(),
            Some(directory.path())
        );

        std::fs::write(directory.path().join("config.json"), b"{}").unwrap();
        let required_marker = done_marker_contents(directory.path());
        std::fs::remove_file(directory.path().join("config.json")).unwrap();
        std::fs::write(&marker, required_marker).unwrap();
        assert_eq!(adoptable_directory(&marker), None);
    }

    #[cfg(unix)]
    #[test]
    fn intact_check_verifies_model_config() {
        use sha2::{Digest, Sha256};
        let directory = tempfile::tempdir().unwrap();
        let blobs = directory.path().join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let config = br#"{"model_type":"deepseek_v3"}"#;
        let digest = format!("{:x}", Sha256::digest(config));
        std::fs::write(blobs.join(&digest), config).unwrap();
        std::os::unix::fs::symlink(
            format!("blobs/{digest}"),
            directory.path().join("config.json"),
        )
        .unwrap();
        assert!(directory_is_intact(directory.path()));

        std::fs::write(blobs.join(&digest), b"{}").unwrap();
        assert!(!directory_is_intact(directory.path()));
    }
}
