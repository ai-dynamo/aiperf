// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hugging Face Hub cache-integrity policy.
//!
//! `hf-hub` stores every downloaded file as `blobs/<etag>` and points the
//! snapshot entry at it. The etag is the content's digest — the LFS SHA-256 for
//! large files, the Git blob object id for small ones — so a cached blob can be
//! verified against its own name with no network access. That matters because
//! `hf-hub`'s transfer renames a short download into place without checking its
//! length (`api/sync.rs`) and its cache-first `get` never revalidates
//! (`api/sync.rs`): a partial blob otherwise survives every retry and
//! is served to the parser as if complete.
//!
//! A caller that has the Hub-reported content length should check both that
//! length and this content identity: equal-length modification is otherwise
//! invisible. Consumers that only have the local cache — the accuracy benchmark
//! resolver and the `hf-hub` tokenizer downloader — use the blob name as their
//! sole offline identity.

use std::path::{Path, PathBuf};

use sha1::Sha1;
use sha2::{Digest, Sha256};

/// Longest blob name accepted as a content digest (a SHA-256 in hex).
const MAX_DIGEST_LEN: usize = 64;

/// How a cached blob's content is named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DigestKind {
    /// A 64-character lowercase hex LFS SHA-256.
    Sha256,
    /// A 40-character lowercase hex Git blob object id.
    GitBlobSha1,
}

/// The outcome of a local cache-integrity check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlobIntegrity {
    /// The content matched the digest its cache entry names.
    Verified,
    /// The cache entry is neither a symlink to a digest-named blob nor a
    /// digest-named file directly under `blobs/` — `hf-hub`'s Windows rename
    /// fallback, or a hand-placed file — so no local digest is available.
    Unverifiable,
}

/// A cached Hugging Face blob that cannot be vouched for.
#[derive(Debug, thiserror::Error)]
pub enum HfCacheError {
    /// The cached file could not be read.
    #[error("reading the cached Hugging Face file {path}: {source}")]
    Read {
        /// The cache path that failed.
        path: PathBuf,
        /// The underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// The content does not match the digest its cache entry names.
    #[error(
        "the cached Hugging Face file {path} is {actual_bytes} bytes but does not match the \
         {algorithm} digest {expected} its cache entry names; it is truncated or corrupt. \
         Delete it and re-run to download it again."
    )]
    Mismatch {
        /// The cache path that failed.
        path: PathBuf,
        /// The digest algorithm the cache entry names.
        algorithm: &'static str,
        /// The digest the cache entry names.
        expected: String,
        /// The cached content's length.
        actual_bytes: u64,
    },
}

/// Verify the cached file at `path` against the digest its cache entry names.
///
/// The content is hashed in bounded chunks rather than buffered whole, so a
/// large co-resident artifact in a shared cache cannot be read into memory by
/// this check.
///
/// # Errors
///
/// [`HfCacheError::Read`] when the file cannot be read or is not a regular
/// file, and [`HfCacheError::Mismatch`] when its content does not match the
/// digest its cache entry names.
pub fn verify_cached_blob(path: &Path) -> Result<BlobIntegrity, HfCacheError> {
    let Some((kind, expected)) = blob_digest(path) else {
        return Ok(BlobIntegrity::Unverifiable);
    };
    let read_error = |source| HfCacheError::Read {
        path: path.to_owned(),
        source,
    };
    let (file, length) = open_regular_file(path).map_err(read_error)?;
    verify_open_blob(path, kind, expected, file, length)
}

/// Verify an already-open cached blob without reopening its path.
///
/// Cache-only dataset readers use this with their no-follow handle. `path`
/// supplies the content identity: either a snapshot link to a digest-named blob
/// or the canonical digest-named blob itself. The handle supplies every byte
/// and the length, so a cache-name substitution cannot change what is verified.
///
/// # Errors
///
/// Same as [`verify_cached_blob`], plus an error reading the handle's metadata.
pub fn verify_cached_blob_handle(
    path: &Path,
    file: std::fs::File,
) -> Result<BlobIntegrity, HfCacheError> {
    let Some((kind, expected)) = blob_digest(path) else {
        return Ok(BlobIntegrity::Unverifiable);
    };
    let metadata = file.metadata().map_err(|source| HfCacheError::Read {
        path: path.to_owned(),
        source,
    })?;
    if !metadata.is_file() {
        return Err(HfCacheError::Read {
            path: path.to_owned(),
            source: non_regular_file(),
        });
    }
    verify_open_blob(path, kind, expected, file, metadata.len())
}

fn verify_open_blob(
    path: &Path,
    kind: DigestKind,
    expected: String,
    mut file: std::fs::File,
    length: u64,
) -> Result<BlobIntegrity, HfCacheError> {
    let read_error = |source| HfCacheError::Read {
        path: path.to_owned(),
        source,
    };
    let actual = match kind {
        DigestKind::Sha256 => sha256_file_hex(&mut file).map_err(read_error)?,
        DigestKind::GitBlobSha1 => git_blob_sha1_file_hex(&mut file, length).map_err(read_error)?,
    };
    if actual == expected {
        Ok(BlobIntegrity::Verified)
    } else {
        Err(HfCacheError::Mismatch {
            path: path.to_owned(),
            algorithm: kind.algorithm(),
            expected,
            actual_bytes: length,
        })
    }
}

/// Verify already-read `bytes` from the cached file at `path`.
///
/// The caller that has the content in memory (the accuracy resolver reads the
/// whole artifact) passes it here so verification adds no second read.
///
/// # Errors
///
/// [`HfCacheError::Mismatch`] when the content does not match the digest its
/// cache entry names.
pub fn verify_cached_blob_bytes(path: &Path, bytes: &[u8]) -> Result<BlobIntegrity, HfCacheError> {
    let Some((kind, expected)) = blob_digest(path) else {
        return Ok(BlobIntegrity::Unverifiable);
    };
    verify_bytes(path, bytes, kind, &expected)
}

fn verify_bytes(
    path: &Path,
    bytes: &[u8],
    kind: DigestKind,
    expected: &str,
) -> Result<BlobIntegrity, HfCacheError> {
    let actual = match kind {
        DigestKind::Sha256 => sha256_hex(bytes),
        DigestKind::GitBlobSha1 => git_blob_sha1_hex(bytes),
    };
    if actual == expected {
        Ok(BlobIntegrity::Verified)
    } else {
        Err(HfCacheError::Mismatch {
            path: path.to_owned(),
            algorithm: kind.algorithm(),
            expected: expected.to_owned(),
            actual_bytes: bytes.len() as u64,
        })
    }
}

impl DigestKind {
    const fn algorithm(self) -> &'static str {
        match self {
            Self::Sha256 => "sha256",
            Self::GitBlobSha1 => "git-blob sha1",
        }
    }
}

/// The digest a cache entry names, either through its snapshot link or through
/// the canonical blob's own file name.
///
/// `hf-hub`'s Unix layout is a relative symlink from the snapshot entry into
/// `blobs/`; the link target's file name is the etag. Cache-only resolution
/// canonicalizes that link to the blob, so a regular file directly under
/// `blobs/` carries the same identity. Any other regular file is either the
/// Windows rename fallback or a hand-placed entry and stays unverifiable.
fn blob_digest(path: &Path) -> Option<(DigestKind, String)> {
    let metadata = std::fs::symlink_metadata(path).ok()?;
    let name = if metadata.file_type().is_symlink() {
        let target = std::fs::read_link(path).ok()?;
        target.file_name()?.to_str()?.to_owned()
    } else if metadata.file_type().is_file()
        && path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|parent| parent == "blobs")
    {
        path.file_name()?.to_str()?.to_owned()
    } else {
        return None;
    };
    if name.len() > MAX_DIGEST_LEN || !name.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let kind = match name.len() {
        64 => DigestKind::Sha256,
        40 => DigestKind::GitBlobSha1,
        _ => return None,
    };
    // `hf-hub` writes lowercase hex; an uppercase name is not one it wrote.
    if name.bytes().any(|byte| byte.is_ascii_uppercase()) {
        return None;
    }
    Some((kind, name))
}

/// Lowercase hex SHA-256 of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// Open a cached blob for hashing only when the opened target is a regular file.
///
/// `O_NONBLOCK` is harmless for a regular file and keeps a Unix FIFO open from
/// waiting for a writer. Checking the opened descriptor rather than only a
/// pre-open stat also refuses a FIFO or device swapped in before the open.
fn open_regular_file(path: &Path) -> std::io::Result<(std::fs::File, u64)> {
    #[cfg(not(unix))]
    if !std::fs::metadata(path)?.is_file() {
        return Err(non_regular_file());
    }

    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(non_regular_file());
    }
    Ok((file, metadata.len()))
}

fn non_regular_file() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "the cached Hugging Face blob is not a regular file",
    )
}

/// Lowercase hex SHA-256 of the opened `file`, hashed in bounded chunks.
fn sha256_file_hex(file: &mut std::fs::File) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    stream_file(file, |chunk| hasher.update(chunk))?;
    Ok(hex(&hasher.finalize()))
}

/// Lowercase hex Git blob object id of the opened `file`: `sha1("blob <len>\0"
/// + bytes)`, hashed in bounded chunks. `length` is the opened file's length.
fn git_blob_sha1_file_hex(file: &mut std::fs::File, length: u64) -> std::io::Result<String> {
    let mut hasher = Sha1::new();
    hasher.update(format!("blob {length}\0").as_bytes());
    stream_file(file, |chunk| hasher.update(chunk))?;
    Ok(hex(&hasher.finalize()))
}

/// Feed the opened file's content to `update` in bounded chunks.
fn stream_file(file: &mut std::fs::File, mut update: impl FnMut(&[u8])) -> std::io::Result<()> {
    use std::io::Read as _;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(());
        }
        update(&buffer[..read]);
    }
}

/// Lowercase hex Git blob object id of `bytes`: `sha1("blob <len>\0" + bytes)`.
fn git_blob_sha1_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha1::new();
    hasher.update(format!("blob {}\0", bytes.len()).as_bytes());
    hasher.update(bytes);
    hex(&hasher.finalize())
}

fn hex(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(digest.len() * 2);
    for byte in digest {
        text.push(HEX[(byte >> 4) as usize] as char);
        text.push(HEX[(byte & 0x0f) as usize] as char);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two names `hf-hub` writes, verified against real content: a 64-hex
    /// LFS SHA-256 and a 40-hex Git blob object id.
    #[cfg(unix)]
    #[test]
    fn verifies_both_hub_digest_names() {
        let content = b"{\"id\":\"t1\"}\n";
        let sha256 = sha256_hex(content);
        let git = git_blob_sha1_hex(content);
        assert_eq!(sha256.len(), 64);
        assert_eq!(git.len(), 40);

        let directory = tempfile::tempdir().unwrap();
        let blobs = directory.path().join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        for name in [&sha256, &git] {
            std::fs::write(blobs.join(name), content).unwrap();
        }
        for name in [&sha256, &git] {
            let pointer = directory.path().join("snapshot");
            let _ = std::fs::remove_file(&pointer);
            std::os::unix::fs::symlink(format!("blobs/{name}"), &pointer).unwrap();
            assert_eq!(
                verify_cached_blob(&pointer).unwrap(),
                BlobIntegrity::Verified,
                "{name}"
            );
            assert_eq!(
                verify_cached_blob_bytes(&pointer, content).unwrap(),
                BlobIntegrity::Verified,
                "{name}"
            );
        }
    }

    #[test]
    fn canonical_blob_identity_is_checked_through_the_supplied_handle() {
        let content = b"{\"id\":\"original\"}\n";
        let modified = b"{\"id\":\"modified\"}\n";
        assert_eq!(content.len(), modified.len());
        let directory = tempfile::tempdir().unwrap();
        let blobs = directory.path().join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let path = blobs.join(sha256_hex(content));
        std::fs::write(&path, content).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        assert_eq!(
            verify_cached_blob_handle(&path, file).unwrap(),
            BlobIntegrity::Verified
        );

        std::fs::write(&path, modified).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        assert!(verify_cached_blob_handle(&path, file).is_err());
    }

    /// A truncated blob names a digest its content does not match, and the
    /// failure names the path and the algorithm instead of a parse offset.
    #[cfg(unix)]
    #[test]
    fn a_truncated_blob_fails_closed_naming_the_cache_path() {
        let content = b"{\"id\":\"t1\"}\n{\"id\":\"t2\"}\n";
        let name = sha256_hex(content);
        let directory = tempfile::tempdir().unwrap();
        let blobs = directory.path().join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let truncated = &content[..9];
        std::fs::write(blobs.join(&name), truncated).unwrap();
        let pointer = directory.path().join("snapshot");
        std::os::unix::fs::symlink(format!("blobs/{name}"), &pointer).unwrap();

        let error = verify_cached_blob(&pointer).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains(&pointer.display().to_string()),
            "{message}"
        );
        assert!(message.contains("sha256"), "{message}");
        assert!(message.contains("9 bytes"), "{message}");
        assert!(message.contains("truncated"), "{message}");
    }

    #[cfg(unix)]
    fn make_fifo(path: &Path) {
        use std::os::unix::ffi::OsStrExt;

        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a live NUL-terminated path; `mkfifo` retains no
        // pointer and the literal mode keeps the node owner-only.
        let created = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(created, 0, "mkfifo: {}", std::io::Error::last_os_error());
    }

    /// Run verification against a non-regular digest-named blob. The watchdog
    /// turns a blocking-open or infinite-read regression into a failed test
    /// instead of hanging the suite.
    #[cfg(unix)]
    fn assert_non_regular_blob_is_refused(create_blob: impl FnOnce(&Path)) {
        let directory = tempfile::tempdir().unwrap();
        let blobs = directory.path().join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let name = "0".repeat(64);
        create_blob(&blobs.join(&name));
        let pointer = directory.path().join("snapshot");
        std::os::unix::fs::symlink(format!("blobs/{name}"), &pointer).unwrap();

        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(verify_cached_blob(&pointer));
        });
        let outcome = receiver
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("non-regular cache verification must not block");
        let error = outcome.expect_err("a non-regular cached blob is refused");
        assert!(
            matches!(
                &error,
                HfCacheError::Read { source, .. }
                    if source.kind() == std::io::ErrorKind::InvalidInput
            ),
            "the refusal is a cache read error: {error}"
        );
        assert!(
            error.to_string().contains("not a regular file"),
            "the refusal names the regular-file rule: {error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_fifo_blob_is_refused_without_blocking() {
        assert_non_regular_blob_is_refused(make_fifo);
    }

    #[cfg(unix)]
    #[test]
    fn a_device_blob_is_refused_without_reading_forever() {
        assert_non_regular_blob_is_refused(|blob| {
            std::os::unix::fs::symlink("/dev/zero", blob).unwrap();
        });
    }

    /// A regular file — `hf-hub`'s Windows rename fallback — carries no local
    /// digest, so it is reported unverifiable rather than assumed intact.
    #[test]
    fn a_non_symlink_entry_is_unverifiable() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("copied");
        std::fs::write(&file, b"content").unwrap();
        assert_eq!(
            verify_cached_blob(&file).unwrap(),
            BlobIntegrity::Unverifiable
        );
    }

    /// A link whose target is not a digest names no content identity; it is
    /// unverifiable, never a mismatch.
    #[cfg(unix)]
    #[test]
    fn a_link_to_a_non_digest_name_is_unverifiable() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("not-a-digest");
        std::fs::write(&target, b"content").unwrap();
        let pointer = directory.path().join("pointer");
        std::os::unix::fs::symlink("not-a-digest", &pointer).unwrap();
        assert_eq!(
            verify_cached_blob(&pointer).unwrap(),
            BlobIntegrity::Unverifiable
        );
    }
}
