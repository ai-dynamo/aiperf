// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Boundary-owned commit of a finalized report projection.
//!
//! The run's authoritative report is written exactly once, atomically, and
//! never over an existing authority. JSON projections use
//! `serde_json::to_string_pretty`; already-encoded artifact bytes can instead be
//! committed verbatim through the same rooted publication owner.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Serialize;

/// A post-commit failure that retains the durable authoritative report.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct ReportCommittedError {
    /// The report that was durably published before the later failure.
    pub report_path: PathBuf,
    /// Secret-safe failure detail.
    pub message: String,
}

/// A rooted report destination that may have been published but was not
/// confirmed durable because a directory sync failed.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct RootedReportCommitStateError {
    /// The intended report destination.
    pub report_path: PathBuf,
    /// Whether publication may have created the destination.
    pub destination_may_exist: bool,
    /// Secret-safe failure detail.
    pub message: String,
}

/// Atomically commit a finalized report projection as pretty JSON to `path`.
///
/// Writes and syncs a sibling temporary file, then atomically links it at
/// `path`. A hard link is a no-replace commit: exactly one concurrent writer
/// can create the destination, and an existing authority is never replaced.
pub fn write_finalized_report_json(value: &impl Serialize, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let json = serde_json::to_string_pretty(value).context("serializing summary report")?;
    let (temporary_path, mut temporary) = create_temporary_report(path)?;
    let result = (|| {
        temporary
            .write_all(json.as_bytes())
            .with_context(|| format!("writing temporary report {}", temporary_path.display()))?;
        temporary
            .sync_all()
            .with_context(|| format!("syncing temporary report {}", temporary_path.display()))?;
        drop(temporary);
        match std::fs::hard_link(&temporary_path, path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                anyhow::bail!(
                    "authoritative native report already exists: {}",
                    path.display()
                );
            }
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "committing temporary report {} to {} without replacement",
                        temporary_path.display(),
                        path.display()
                    )
                });
            }
        }
        let post_commit = (|| {
            std::fs::remove_file(&temporary_path).with_context(|| {
                format!(
                    "removing committed temporary report {}",
                    temporary_path.display()
                )
            })?;
            sync_report_parent(path)
        })();
        post_commit.map_err(|error| {
            anyhow::Error::new(ReportCommittedError {
                report_path: path.to_path_buf(),
                message: format!("post-commit report finalization failed: {error:#}"),
            })
        })
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary_path);
    }
    result
}

/// Atomically commit JSON below `root` without following any relative path
/// component. This is for artifact sidecars whose relative destination is
/// authored input; ordinary report paths retain their existing API.
#[cfg(target_os = "linux")]
pub fn write_finalized_report_json_under(
    root: impl AsRef<Path>,
    relative: impl AsRef<Path>,
    value: &impl Serialize,
) -> Result<()> {
    let json = serde_json::to_string_pretty(value).context("serializing summary report")?;
    write_finalized_report_bytes_under(root, relative, json.as_bytes())
}

/// Atomically commit exact artifact bytes below `root` without replacing an
/// existing destination or following any relative path component.
///
/// The bytes are not parsed, serialized, or newline-normalized. The existing
/// root is opened no-follow, relative parent directories are created as needed,
/// and a synced unnamed temporary inode is linked at the pinned destination.
/// Failure leaves no named temporary file. A directory-sync failure after
/// publication returns [`RootedReportCommitStateError`]; the destination may
/// already exist. Linux O_TMPFILE support is required; other targets fail closed.
#[cfg(target_os = "linux")]
pub fn write_finalized_report_bytes_under(
    root: impl AsRef<Path>,
    relative: impl AsRef<Path>,
    bytes: &[u8],
) -> Result<()> {
    write_finalized_report_bytes_under_with(
        root,
        relative,
        bytes,
        |source_directory, source, destination_directory, destination, flags| {
            // SAFETY: publication retains both descriptors and both C strings
            // for the entire syscall, including the procfd retry.
            let linked = unsafe {
                libc::linkat(
                    source_directory,
                    source.as_ptr(),
                    destination_directory,
                    destination.as_ptr(),
                    flags,
                )
            };
            if linked == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        },
    )
}

#[cfg(target_os = "linux")]
fn write_finalized_report_bytes_under_with(
    root: impl AsRef<Path>,
    relative: impl AsRef<Path>,
    bytes: &[u8],
    mut link: impl FnMut(
        std::os::fd::RawFd,
        &std::ffi::CStr,
        std::os::fd::RawFd,
        &std::ffi::CStr,
        libc::c_int,
    ) -> std::io::Result<()>,
) -> Result<()> {
    use std::ffi::{CString, OsString};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;

    fn c_name(name: &std::ffi::OsStr, context: &str) -> Result<CString> {
        CString::new(name.as_bytes()).with_context(|| format!("{context} contains NUL"))
    }

    fn open_directory_at(
        parent: &std::fs::File,
        name: &std::ffi::OsStr,
    ) -> Result<(std::fs::File, bool)> {
        let name = c_name(name, "report directory component")?;
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        let open = || unsafe { libc::openat(parent.as_raw_fd(), name.as_ptr(), flags) };
        let mut fd = open();
        let mut created = false;
        if fd < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::NotFound {
            let mkdir = unsafe { libc::mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o700) };
            if mkdir == 0 {
                created = true;
            } else if std::io::Error::last_os_error().kind() != std::io::ErrorKind::AlreadyExists {
                return Err(std::io::Error::last_os_error())
                    .with_context(|| format!("creating report directory component {:?}", name));
            }
            fd = open();
        }
        if fd < 0 {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("opening report directory component {:?}", name));
        }
        // `openat` returned a newly owned descriptor on the successful branch.
        Ok((unsafe { std::fs::File::from_raw_fd(fd) }, created))
    }

    let root = root.as_ref();
    let relative = relative.as_ref();
    let mut components = relative
        .components()
        .map(|component| match component {
            std::path::Component::Normal(name) => Ok(name.to_os_string()),
            _ => anyhow::bail!(
                "rooted report path must contain only normal relative components: {}",
                relative.display()
            ),
        })
        .collect::<Result<Vec<OsString>>>()?;
    let file_name = components.pop().ok_or_else(|| {
        anyhow::anyhow!("rooted report path cannot be empty: {}", relative.display())
    })?;
    let mut root_options = OpenOptions::new();
    root_options.read(true);
    use std::os::unix::fs::OpenOptionsExt;
    root_options.custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC);
    let root_directory = root_options
        .open(root)
        .with_context(|| format!("opening report root {}", root.display()))?;
    let mut directories = vec![root_directory];
    for component in components {
        let parent = directories
            .last()
            .ok_or_else(|| anyhow::anyhow!("rooted report directory stack is empty"))?;
        let (child, created) = open_directory_at(parent, &component)?;
        if created {
            parent
                .sync_all()
                .context("syncing parent after creating rooted report directory")?;
            child
                .sync_all()
                .context("syncing newly created rooted report directory")?;
        }
        directories.push(child);
    }
    let parent = directories
        .last()
        .ok_or_else(|| anyhow::anyhow!("rooted report directory stack is empty"))?;
    let file_name = c_name(&file_name, "rooted report file name")?;
    let current_directory = CString::new(".").context("constructing rooted report directory")?;
    // O_TMPFILE creates an inode with no directory entry, so publication can
    // link the still-open inode without ever re-resolving an attacker-writable
    // temporary pathname. Filesystems that cannot provide this primitive fail
    // closed rather than falling back to a named temporary file.
    let temporary_fd = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            current_directory.as_ptr(),
            libc::O_WRONLY | libc::O_TMPFILE | libc::O_CLOEXEC,
            0o600,
        )
    };
    if temporary_fd < 0 {
        return Err(std::io::Error::last_os_error())
            .context("creating unnamed rooted report temporary inode with O_TMPFILE");
    }
    // `openat` returned a uniquely owned unnamed inode.
    let mut temporary_file = unsafe { std::fs::File::from_raw_fd(temporary_fd) };
    let empty_name = CString::new(Vec::<u8>::new())
        .context("constructing empty rooted report source descriptor name")?;
    (|| {
        temporary_file
            .write_all(bytes)
            .context("writing rooted report temporary file")?;
        temporary_file
            .sync_all()
            .context("syncing rooted report temporary file")?;
        let publication = match link(
            temporary_file.as_raw_fd(),
            &empty_name,
            parent.as_raw_fd(),
            &file_name,
            libc::AT_EMPTY_PATH,
        ) {
            Err(error) if matches!(error.raw_os_error(), Some(libc::ENOENT | libc::EPERM)) => {
                let source = CString::new(format!("/proc/self/fd/{}", temporary_file.as_raw_fd()))
                    .context("constructing unnamed rooted report procfd source")?;
                // Follow only our retained inode's procfd magic link. The
                // destination remains relative to the pinned no-follow parent,
                // and linkat still refuses replacement. Older kernels require
                // this unprivileged form instead of AT_EMPTY_PATH.
                link(
                    libc::AT_FDCWD,
                    &source,
                    parent.as_raw_fd(),
                    &file_name,
                    libc::AT_SYMLINK_FOLLOW,
                )
            }
            result => result,
        };
        if let Err(error) = publication {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                anyhow::bail!(
                    "authoritative rooted report already exists: {}",
                    relative.display()
                );
            }
            return Err(error)
                .context("committing unnamed O_TMPFILE rooted report without replacement");
        }
        // The linked destination exists now, but it is not authoritative until
        // the leaf and every directory created on its path have been synced.
        // There is no temporary directory entry to clean up: dropping the
        // descriptor merely releases the already-linked inode.
        let durability = directories.iter().rev().try_for_each(|directory| {
            directory
                .sync_all()
                .context("syncing rooted report directory after publication")
        });
        if let Err(error) = durability {
            return Err(anyhow::Error::new(RootedReportCommitStateError {
                report_path: root.join(relative),
                destination_may_exist: true,
                message: format!(
                    "rooted report publication may exist but directory durability was not confirmed: {error:#}"
                ),
            }));
        }
        drop(temporary_file);
        Ok(())
    })()
}

/// Rooted no-follow artifact writes require Linux unnamed-inode descriptor
/// APIs. Failing closed avoids silently regressing to a path-based traversal.
#[cfg(not(target_os = "linux"))]
pub fn write_finalized_report_json_under(
    _root: impl AsRef<Path>,
    _relative: impl AsRef<Path>,
    _value: &impl Serialize,
) -> Result<()> {
    anyhow::bail!("rooted no-follow report writes require Linux O_TMPFILE support")
}

/// Rooted no-follow byte writes require Linux unnamed-inode descriptor APIs.
/// Failing closed avoids silently regressing to a path-based traversal.
#[cfg(not(target_os = "linux"))]
pub fn write_finalized_report_bytes_under(
    _root: impl AsRef<Path>,
    _relative: impl AsRef<Path>,
    _bytes: &[u8],
) -> Result<()> {
    anyhow::bail!("rooted no-follow report writes require Linux O_TMPFILE support")
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static FAIL_REPORT_DIRECTORY_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Force the immediate report-directory sync to fail with `EIO` on this thread.
///
/// This exercises the production report-commit error path without changing
/// its terminal handling of filesystem failures.
#[cfg(any(test, feature = "test-util"))]
pub fn inject_report_directory_sync_failure(fail: bool) {
    FAIL_REPORT_DIRECTORY_SYNC.with(|flag| flag.set(fail));
}

#[cfg(unix)]
fn sync_report_parent(path: &Path) -> Result<()> {
    sync_report_parent_with(
        path,
        |directory| std::fs::File::open(directory),
        |_, handle| {
            #[cfg(any(test, feature = "test-util"))]
            if FAIL_REPORT_DIRECTORY_SYNC.with(std::cell::Cell::get) {
                return Err(std::io::Error::from_raw_os_error(libc::EIO));
            }
            handle.sync_all()
        },
    )
}

#[cfg(unix)]
fn sync_report_parent_with(
    path: &Path,
    mut open_directory: impl FnMut(&Path) -> std::io::Result<std::fs::File>,
    mut sync_directory: impl FnMut(&Path, &std::fs::File) -> std::io::Result<()>,
) -> Result<()> {
    let mut directory = report_parent(path);
    let mut is_report_directory = true;
    loop {
        let handle = match open_directory(directory) {
            Err(error)
                if !is_report_directory && error.kind() == std::io::ErrorKind::PermissionDenied =>
            {
                // The report directory was already synced. Ancestor namespaces
                // above a search-only boundary belong to the administrator's
                // durability domain, not this report's local commit guarantee.
                tracing::debug!(
                    directory = %directory.display(),
                    error = %error,
                    "report directory synced; namespace durability at and above this read-denied ancestor is not established"
                );
                return Ok(());
            }
            result => result.with_context(|| {
                format!("opening report directory {} for sync", directory.display())
            })?,
        };
        match sync_directory(directory, &handle) {
            Err(error)
                if !is_report_directory
                    && (error.kind() == std::io::ErrorKind::PermissionDenied
                        || error.raw_os_error().is_some_and(|code| {
                            code == libc::EINVAL
                                || code == libc::ENOTSUP
                                || code == libc::EOPNOTSUPP
                        })) =>
            {
                // An ancestor may be an administrator-owned automount or
                // read-only namespace with no directory-fsync operation.
                // The report's own directory remains fully strict.
                tracing::debug!(
                    directory = %directory.display(),
                    error = %error,
                    "report directory synced; namespace durability at and above this unsyncable ancestor is not established"
                );
                return Ok(());
            }
            result => result
                .with_context(|| format!("syncing report directory {}", directory.display()))?,
        }
        is_report_directory = false;
        let Some(parent) = directory
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        else {
            return Ok(());
        };
        if parent == directory {
            return Ok(());
        }
        directory = parent;
    }
}

fn report_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

#[cfg(not(unix))]
fn sync_report_parent(_path: &Path) -> Result<()> {
    Ok(())
}

fn create_temporary_report(path: &Path) -> Result<(PathBuf, std::fs::File)> {
    let parent = report_parent(path);
    std::fs::create_dir_all(parent)
        .with_context(|| format!("creating report directory {}", parent.display()))?;
    let file_name = path.file_name().ok_or_else(|| {
        anyhow::anyhow!("native report path has no file name: {}", path.display())
    })?;
    for sequence in 0..1_024_u16 {
        let temporary_path = parent.join(format!(
            ".{}.{}.{}.tmp",
            file_name.to_string_lossy(),
            std::process::id(),
            sequence
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary_path)
        {
            Ok(file) => return Ok((temporary_path, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("creating temporary report {}", temporary_path.display())
                });
            }
        }
    }
    anyhow::bail!(
        "could not reserve a temporary report beside {}",
        path.display()
    )
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use super::*;

    // tracing-core's single-subscriber fast path registers new callsites against
    // the registering thread's default dispatcher. Do not let the no-subscriber
    // fixture first-register our DEBUG callsite while its capture peer is active.
    #[cfg(unix)]
    static PARENT_SYNC_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(unix)]
    #[test]
    fn parent_sync_stops_only_at_read_denied_ancestor_after_report_directory_sync() {
        let _guard = PARENT_SYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("run");
        std::fs::create_dir(&output).unwrap();
        let report = output.join("aiperf-v2.json");
        let mut opened = Vec::new();
        sync_report_parent_with(
            &report,
            |path| {
                opened.push(path.to_path_buf());
                if path == directory.path() {
                    Err(std::io::Error::from_raw_os_error(libc::EACCES))
                } else {
                    std::fs::File::open(path)
                }
            },
            |_, handle| handle.sync_all(),
        )
        .unwrap();
        assert_eq!(opened, vec![output.clone(), directory.path().to_path_buf()]);

        for error in [libc::EACCES, libc::EIO] {
            assert!(
                sync_report_parent_with(
                    &report,
                    |_| Err(std::io::Error::from_raw_os_error(error)),
                    |_, handle| handle.sync_all(),
                )
                .is_err(),
                "the immediate report directory must always be synced"
            );
        }
        assert!(
            sync_report_parent_with(
                &report,
                |path| {
                    if path == directory.path() {
                        Err(std::io::Error::from_raw_os_error(libc::EIO))
                    } else {
                        std::fs::File::open(path)
                    }
                },
                |_, handle| handle.sync_all(),
            )
            .is_err(),
            "non-permission ancestor errors must not be downgraded"
        );
    }

    #[cfg(unix)]
    #[test]
    fn parent_sync_qualifies_only_permission_or_unsupported_ancestor_sync() {
        let _guard = PARENT_SYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        #[derive(Clone, Default)]
        struct Capture(Arc<std::sync::Mutex<Vec<String>>>);
        impl tracing::field::Visit for Capture {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0.lock().unwrap().push(format!("{field}={value:?}"));
            }
        }
        impl tracing::Subscriber for Capture {
            fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                assert_eq!(*event.metadata().level(), tracing::Level::DEBUG);
                event.record(&mut self.clone());
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }

        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("run");
        std::fs::create_dir(&output).unwrap();
        let report = output.join("aiperf-v2.json");
        // Opening an ancestor can fail before there is a handle to sync. Its
        // DEBUG boundary must qualify durability just like an unsupported sync.
        let capture = Capture::default();
        let mut synced = Vec::new();
        tracing::subscriber::with_default(capture.clone(), || {
            sync_report_parent_with(
                &report,
                |path| {
                    if path == directory.path() {
                        Err(std::io::Error::from_raw_os_error(libc::EACCES))
                    } else {
                        std::fs::File::open(path)
                    }
                },
                |path, handle| {
                    synced.push(path.to_path_buf());
                    handle.sync_all()
                },
            )
            .unwrap();
        });
        assert_eq!(synced, vec![output.clone()]);
        let fields = capture.0.lock().unwrap().join(" ");
        assert!(
            fields.contains("namespace durability at and above"),
            "{fields}"
        );
        assert!(fields.contains("not established"), "{fields}");
        assert!(
            fields.contains(directory.path().to_str().unwrap()),
            "{fields}"
        );

        for error in [libc::EACCES, libc::EINVAL, libc::ENOTSUP, libc::EOPNOTSUPP] {
            let capture = Capture::default();
            let mut synced = Vec::new();
            tracing::subscriber::with_default(capture.clone(), || {
                sync_report_parent_with(
                    &report,
                    |path| std::fs::File::open(path),
                    |path, handle| {
                        synced.push(path.to_path_buf());
                        if path == directory.path() {
                            Err(std::io::Error::from_raw_os_error(error))
                        } else {
                            handle.sync_all()
                        }
                    },
                )
                .unwrap();
            });
            assert_eq!(synced, vec![output.clone(), directory.path().to_path_buf()]);
            let fields = capture.0.lock().unwrap().join(" ");
            assert!(
                fields.contains("namespace durability at and above"),
                "{fields}"
            );
            assert!(fields.contains("not established"), "{fields}");
            assert!(
                fields.contains(directory.path().to_str().unwrap()),
                "{fields}"
            );
        }
        for error in [
            libc::EACCES,
            libc::EINVAL,
            libc::ENOTSUP,
            libc::EOPNOTSUPP,
            libc::EIO,
        ] {
            let mut synced = Vec::new();
            assert!(
                sync_report_parent_with(
                    &report,
                    |path| std::fs::File::open(path),
                    |path, _| {
                        synced.push(path.to_path_buf());
                        Err(std::io::Error::from_raw_os_error(error))
                    },
                )
                .is_err(),
                "immediate report-directory sync must remain strict: {error}"
            );
            assert_eq!(synced, vec![output.clone()]);
        }
        assert!(
            sync_report_parent_with(
                &report,
                |path| std::fs::File::open(path),
                |path, handle| {
                    if path == directory.path() {
                        Err(std::io::Error::from_raw_os_error(libc::EIO))
                    } else {
                        handle.sync_all()
                    }
                },
            )
            .is_err(),
            "genuine ancestor I/O failures must remain terminal"
        );
    }

    #[test]
    fn concurrent_writers_commit_exactly_one_report() {
        // The winning writer also reaches the real parent-sync DEBUG callsites.
        #[cfg(unix)]
        let _guard = PARENT_SYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("aiperf-v2.json");
        let barrier = Arc::new(Barrier::new(2));
        let writers = ["first", "second"].map(|value| {
            let barrier = Arc::clone(&barrier);
            let path = path.clone();
            std::thread::spawn(move || {
                barrier.wait();
                write_finalized_report_json(&serde_json::json!({"writer": value}), path)
            })
        });

        let outcomes = writers.map(|writer| writer.join().unwrap());
        assert_eq!(outcomes.iter().filter(|outcome| outcome.is_ok()).count(), 1);
        assert_eq!(
            outcomes.iter().filter(|outcome| outcome.is_err()).count(),
            1
        );
        let written: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert!(matches!(
            written["writer"].as_str(),
            Some("first" | "second")
        ));
        assert!(std::fs::read_dir(directory.path()).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".tmp")
        }));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rooted_writer_refuses_a_symlinked_parent_without_writing_outside_root() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join("linked")).unwrap();

        let error = write_finalized_report_json_under(
            root.path(),
            Path::new("linked/provider.json"),
            &serde_json::json!({"provider": "test"}),
        )
        .expect_err("a symlinked relative parent must be rejected")
        .to_string();

        assert!(
            error.contains("opening report directory component"),
            "{error}"
        );
        assert!(!outside.path().join("provider.json").exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rooted_writer_preserves_non_utf8_file_names() {
        use std::os::unix::ffi::OsStringExt;

        let root = tempfile::tempdir().unwrap();
        let relative = PathBuf::from(std::ffi::OsString::from_vec(b"provider-\xff.json".to_vec()));

        write_finalized_report_json_under(
            root.path(),
            &relative,
            &serde_json::json!({"provider": "test"}),
        )
        .expect("a valid non-UTF-8 file name must remain addressable");

        assert!(root.path().join(relative).is_file());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rooted_writer_refuses_existing_regular_and_symlink_destinations() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let victim = outside.path().join("victim.json");
        std::fs::write(&victim, "outside-original").unwrap();
        std::fs::write(root.path().join("existing.json"), "inside-original").unwrap();
        std::os::unix::fs::symlink(&victim, root.path().join("linked.json")).unwrap();

        for leaf in ["existing.json", "linked.json"] {
            let error = write_finalized_report_json_under(
                root.path(),
                Path::new(leaf),
                &serde_json::json!({"provider": "replacement"}),
            )
            .expect_err("rooted publication must never replace an existing entry");
            assert!(error.to_string().contains("already exists"), "{error:#}");
        }
        assert_eq!(
            std::fs::read(root.path().join("existing.json")).unwrap(),
            b"inside-original"
        );
        assert_eq!(std::fs::read(&victim).unwrap(), b"outside-original");
        assert!(
            std::fs::symlink_metadata(root.path().join("linked.json"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 2);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rooted_concurrent_writers_publish_exactly_one_complete_report() {
        let root = tempfile::tempdir().unwrap();
        let barrier = Arc::new(Barrier::new(2));
        let writers = ["first", "second"].map(|writer| {
            let root = root.path().to_path_buf();
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                write_finalized_report_json_under(
                    root,
                    Path::new("provider.json"),
                    &serde_json::json!({"writer": writer}),
                )
            })
        });
        let outcomes = writers.map(|writer| writer.join().unwrap());
        assert_eq!(outcomes.iter().filter(|result| result.is_ok()).count(), 1);
        assert_eq!(outcomes.iter().filter(|result| result.is_err()).count(), 1);
        let written: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.path().join("provider.json")).unwrap())
                .unwrap();
        assert!(matches!(
            written["writer"].as_str(),
            Some("first" | "second")
        ));
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rooted_writer_procfd_retry_publishes_the_same_unnamed_inode() {
        use std::os::unix::fs::MetadataExt;

        for first_error in [libc::ENOENT, libc::EPERM] {
            let root = tempfile::tempdir().unwrap();
            let payload = b"{ \"provider\" : \"unprivileged\" }\r\n";
            let mut trials = Vec::new();
            let mut source_identity = None;
            let mut retained_parent = None;
            write_finalized_report_bytes_under_with(
                root.path(),
                Path::new("provider.json"),
                payload,
                |source_fd, source, parent_fd, destination, flags| {
                    trials.push(flags);
                    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
                    if flags == libc::AT_EMPTY_PATH {
                        assert!(source.to_bytes().is_empty());
                        assert_eq!(
                            std::fs::read(format!("/proc/self/fd/{source_fd}")).unwrap(),
                            payload
                        );
                        let metadata =
                            std::fs::metadata(format!("/proc/self/fd/{source_fd}")).unwrap();
                        assert_eq!(metadata.nlink(), 0);
                        source_identity = Some((metadata.dev(), metadata.ino()));
                        retained_parent = Some(parent_fd);
                        Err(std::io::Error::from_raw_os_error(first_error))
                    } else {
                        assert_eq!(flags, libc::AT_SYMLINK_FOLLOW);
                        assert_eq!(source_fd, libc::AT_FDCWD);
                        assert!(source.to_bytes().starts_with(b"/proc/self/fd/"));
                        assert_eq!(Some(parent_fd), retained_parent);
                        assert_eq!(destination.to_bytes(), b"provider.json");
                        // SAFETY: the production helper retains the source inode,
                        // destination directory, and both names during this call.
                        let linked = unsafe {
                            libc::linkat(
                                source_fd,
                                source.as_ptr(),
                                parent_fd,
                                destination.as_ptr(),
                                flags,
                            )
                        };
                        if linked == 0 {
                            Ok(())
                        } else {
                            Err(std::io::Error::last_os_error())
                        }
                    }
                },
            )
            .unwrap();
            assert_eq!(trials, [libc::AT_EMPTY_PATH, libc::AT_SYMLINK_FOLLOW]);
            let destination = root.path().join("provider.json");
            let metadata = std::fs::metadata(&destination).unwrap();
            assert_eq!(Some((metadata.dev(), metadata.ino())), source_identity);
            assert_eq!(metadata.nlink(), 1);
            assert_eq!(metadata.mode() & 0o077, 0);
            assert_eq!(std::fs::read(destination).unwrap(), payload);
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rooted_writer_publication_failures_remain_terminal_without_named_sources() {
        for (first_error, retry_error) in [
            (libc::ENOENT, Some(libc::ENOENT)),
            (libc::EPERM, Some(libc::EPERM)),
            (libc::ENOENT, Some(libc::EACCES)),
            (libc::EIO, None),
            (libc::EEXIST, None),
        ] {
            let root = tempfile::tempdir().unwrap();
            let outside = tempfile::tempdir().unwrap();
            let victim = outside.path().join("victim.json");
            std::fs::write(&victim, "unchanged").unwrap();
            let mut trials = Vec::new();
            let error = write_finalized_report_bytes_under_with(
                root.path(),
                Path::new("provider.json"),
                b"{\"provider\":\"must-not-publish\"}\n",
                |_, _, _, _, flags| {
                    trials.push(flags);
                    let errno = if flags == libc::AT_EMPTY_PATH {
                        first_error
                    } else {
                        assert_eq!(flags, libc::AT_SYMLINK_FOLLOW);
                        retry_error.expect("non-retryable errors must not reach procfd publication")
                    };
                    Err(std::io::Error::from_raw_os_error(errno))
                },
            )
            .expect_err("publication failures must remain terminal");
            if retry_error.is_some() {
                assert_eq!(trials, [libc::AT_EMPTY_PATH, libc::AT_SYMLINK_FOLLOW]);
            } else {
                assert_eq!(trials, [libc::AT_EMPTY_PATH]);
            }
            if first_error == libc::EEXIST {
                assert!(error.to_string().contains("already exists"));
            } else {
                assert_eq!(
                    error
                        .downcast_ref::<std::io::Error>()
                        .unwrap()
                        .raw_os_error(),
                    Some(retry_error.unwrap_or(first_error))
                );
            }
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
            assert_eq!(std::fs::read(victim).unwrap(), b"unchanged");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rooted_writer_never_falls_back_to_a_named_temporary_file() {
        let root = tempfile::tempdir().unwrap();
        let file_name = "provider.json";
        for sequence in 0..1_024_u16 {
            std::fs::write(
                root.path().join(format!(
                    ".{file_name}.{}.{}.tmp",
                    std::process::id(),
                    sequence
                )),
                "attacker-controlled",
            )
            .unwrap();
        }

        let result = write_finalized_report_json_under(
            root.path(),
            Path::new(file_name),
            &serde_json::json!({"provider": "test"}),
        );
        match result {
            Ok(()) => assert!(root.path().join(file_name).is_file()),
            Err(error) => assert!(
                error.to_string().contains("O_TMPFILE"),
                "an unsupported unnamed temporary inode must fail closed: {error:#}"
            ),
        }
    }
}
