// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded reads for tokenizer metadata loaded from local or Hub-cache paths.

use std::io::Read as _;
use std::path::Path;

use crate::model::exchange::{TokenizerError, TokenizerResult};

/// Read bound for each tokenizer metadata file.
///
/// Tokenizer metadata is remote input: a Hub snapshot comes from a repository
/// the user names, so the read is bounded instead of trusting the file's size.
/// The bound is orders of magnitude above any real metadata file (the largest
/// known `tokenizer_config.json`, Qwen3-235B, is under 10 KiB) and matches the
/// model-config bound this module owns, so no healthy
/// tokenizer is refused by it.
///
/// A file past the bound is *reported*, never silently reinterpreted as an
/// absent file. Which outcome that is belongs to the caller and is documented
/// at each site: `tokenizer_config.json` and `config.json` are semantics-bearing
/// and fail the load; `special_tokens_map.json`, `generation_config.json` and
/// `chat_template.jinja` are best-effort and warn before degrading to their
/// documented fallback.
pub(crate) const MAX_METADATA_BYTES: u64 = 16 * 1024 * 1024;

/// Read bound for each primary tokenizer artifact.
///
/// This matches the established token-alphabet `tokenizer.json` budget, which
/// already admits real large-vocabulary tokenizers. Applying the same 512 MiB
/// ceiling to base64-rank tiktoken files keeps primary loaders consistent while
/// bounding the allocation made before parsing repository-controlled input.
pub(crate) const MAX_TOKENIZER_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// Open a regular file without allowing a path replacement to block the caller.
///
/// Returns `None` when the path has no directory entry, resolves to nothing (a
/// dangling symlink), or is not a regular file. The path and opened file follow
/// symlinks intentionally, because Hub snapshot entries link into the blob
/// store; this is not a no-follow open. Unix opens use `O_NONBLOCK`, and every
/// opened descriptor is revalidated before any read so a regular-file-to-FIFO
/// replacement cannot suspend the caller waiting for a writer.
pub fn open_regular_file(path: &Path) -> TokenizerResult<Option<std::fs::File>> {
    open_regular_file_with(path, open_nonblocking)
}

/// Open with the platform's nonblocking regular-file policy.
fn open_nonblocking(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NONBLOCK);
    }
    options.open(path)
}

/// The shared stat/open/descriptor-validation sequence, with the open call
/// injectable so the replacement race can be scheduled deterministically in a
/// test.
fn open_regular_file_with(
    path: &Path,
    open: impl FnOnce(&Path) -> std::io::Result<std::fs::File>,
) -> TokenizerResult<Option<std::fs::File>> {
    let unreadable = |error: std::io::Error| {
        TokenizerError::Load(format!("reading {}: {error}", path.display()))
    };
    match std::fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => {}
        Ok(_) => return Ok(None),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(unreadable(error)),
    }
    let file = match open(path) {
        Ok(file) => file,
        // The entry vanished between the stat and the open: absent, not unreadable.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(unreadable(error)),
    };
    match file.metadata() {
        Ok(metadata) if metadata.is_file() => Ok(Some(file)),
        Ok(_) => Ok(None),
        Err(error) => Err(unreadable(error)),
    }
}

/// Read at most `limit` bytes from `path`.
///
/// Returns `None` when the path has no directory entry, resolves to nothing (a
/// dangling symlink), or is not a regular file. Returns `Err` when it exists but
/// cannot be read or is longer than `limit`. A known-oversize descriptor is
/// rejected before allocation; the extra byte read also catches growth or a
/// size change after that metadata check without reading the whole file.
pub(crate) fn read_bounded(path: &Path, limit: u64) -> TokenizerResult<Option<Vec<u8>>> {
    let unreadable = |error: std::io::Error| {
        TokenizerError::Load(format!("reading {}: {error}", path.display()))
    };
    let oversize = || {
        TokenizerError::Load(format!(
            "{} exceeds the {limit}-byte read bound",
            path.display()
        ))
    };
    let Some(file) = open_regular_file(path)? else {
        return Ok(None);
    };
    if file.metadata().map_err(&unreadable)?.len() > limit {
        return Err(oversize());
    }
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(unreadable)?;
    if bytes.len() as u64 > limit {
        return Err(oversize());
    }
    Ok(Some(bytes))
}

/// A syntactically VALID JSON document one byte past [`MAX_METADATA_BYTES`].
///
/// Oversize tests use this rather than whitespace padding so they cannot pass
/// merely because the parser rejects the fixture: the read bound is then the
/// only reason the file is not consumed.
#[cfg(test)]
pub(crate) fn oversized_valid_json_document() -> String {
    let padding = usize::try_from(MAX_METADATA_BYTES).expect("16 MiB fits in usize");
    format!(
        r#"{{"bos_token":"<s>","pad_token":"{}"}}"#,
        "x".repeat(padding)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_a_regular_file_and_reports_absent_paths() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer_config.json");
        std::fs::write(&path, b"{}").unwrap();
        assert_eq!(
            read_bounded(&path, 16).unwrap().as_deref(),
            Some(&b"{}"[..])
        );
        assert!(
            read_bounded(&directory.path().join("absent.json"), 16)
                .unwrap()
                .is_none()
        );
    }

    /// A directory has an entry but is not a regular file, so it reads as
    /// absent. `File::open` succeeds on a directory and the first read returns
    /// `EISDIR`, which would otherwise turn a benign stray directory into a
    /// fatal load error.
    #[test]
    fn a_directory_is_not_a_regular_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer_config.json");
        std::fs::create_dir(&path).unwrap();
        assert!(read_bounded(&path, 16).unwrap().is_none());
    }

    /// A dangling symlink has a directory entry but resolves to nothing.
    #[cfg(unix)]
    #[test]
    fn a_dangling_symlink_reads_as_absent() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer_config.json");
        std::os::unix::fs::symlink(directory.path().join("missing-blob"), &path).unwrap();
        assert!(read_bounded(&path, 16).unwrap().is_none());
    }

    /// Hub snapshots store every file as a symlink into the blob store, so the
    /// stat must follow links.
    #[cfg(unix)]
    #[test]
    fn a_symlink_to_a_regular_file_is_followed() {
        let directory = tempfile::tempdir().unwrap();
        let blob = directory.path().join("blob");
        std::fs::write(&blob, b"{}").unwrap();
        let path = directory.path().join("tokenizer_config.json");
        std::os::unix::fs::symlink(&blob, &path).unwrap();
        assert_eq!(
            read_bounded(&path, 16).unwrap().as_deref(),
            Some(&b"{}"[..])
        );
    }

    /// A FIFO must be refused without blocking: opening one for reading can
    /// otherwise wait forever for a writer. The call runs on a worker thread so
    /// a regression fails the test instead of hanging the suite.
    #[cfg(unix)]
    #[test]
    fn a_fifo_is_refused_without_being_opened() {
        use std::os::unix::ffi::OsStrExt;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer_config.json");
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes())
            .expect("a tempdir path contains no interior NUL");
        // SAFETY: `c_path` is a valid NUL-terminated path and the mode is a
        // literal permission mask; `mkfifo` neither reads nor writes the
        // pointed-to bytes.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(read_bounded(&path, 16).map(|bytes| bytes.is_none()));
        });
        // `TokenizerError` and `RecvTimeoutError` are not `PartialEq`, so the
        // outcome is matched rather than compared.
        assert!(
            matches!(
                receiver.recv_timeout(std::time::Duration::from_secs(10)),
                Ok(Ok(true))
            ),
            "a FIFO must read as absent without blocking"
        );
    }

    /// Replace a regular file with a FIFO in the exact stat-to-open window.
    /// The nonblocking open must succeed, then descriptor validation must reject
    /// the replacement rather than allowing a blocking read or a writer wait.
    #[cfg(unix)]
    #[test]
    fn regular_to_fifo_replacement_is_rejected_at_open() {
        use std::os::unix::ffi::OsStrExt;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer_config.json");
        std::fs::write(&path, b"{}").unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = open_regular_file_with(&path, |candidate| {
                std::fs::remove_file(candidate).unwrap();
                let c_path = std::ffi::CString::new(candidate.as_os_str().as_bytes())
                    .expect("a tempdir path contains no interior NUL");
                // SAFETY: `c_path` is a valid NUL-terminated path and `mkfifo`
                // only creates the named FIFO with the literal permission mask.
                assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
                open_nonblocking(candidate)
            })
            .map(|file| file.is_none());
            let _ = sender.send(result);
        });
        assert!(
            matches!(
                receiver.recv_timeout(std::time::Duration::from_secs(10)),
                Ok(Ok(true))
            ),
            "a regular-file-to-FIFO replacement must not block or validate"
        );
    }

    /// A VALID document past the bound is reported, not read as absent.
    #[test]
    fn a_valid_oversized_document_reports_the_bound() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer_config.json");
        let document = format!(r#"{{"bos_token":"<s>","pad_token":"{}"}}"#, " ".repeat(64));
        serde_json::from_str::<serde_json::Value>(&document)
            .expect("the oversized fixture must be valid JSON");
        std::fs::write(&path, &document).unwrap();
        let error = read_bounded(&path, 32).unwrap_err().to_string();
        assert!(error.contains("exceeds the 32-byte read bound"), "{error}");
    }
}
