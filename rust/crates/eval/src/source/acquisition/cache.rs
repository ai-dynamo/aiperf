// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Persistent source objects, copied through no-follow custody into a fresh trusted Git
//! repository on every use. Cache configuration, refs, hooks and alternates never reach Git.
//! Receipts count net on-disk object-file growth, not HTTP wire traffic, and are not authority.

use std::path::PathBuf;

#[cfg(unix)]
const WALL: std::time::Duration = std::time::Duration::from_secs(600);

/// The existing source-operation wall policy, shared by conversion and fetch.
#[cfg(unix)]
pub(crate) fn operation_deadline() -> std::time::Instant {
    std::time::Instant::now() + WALL
}

/// Share the existing diagnostic bound without imposing a source-content ceiling.
#[cfg(unix)]
pub(crate) fn diagnostic_limit() -> u64 {
    unix::MAX_DIAGNOSTIC_BYTES
}

/// Explicit acquisition policy shared by the dataset CLI and shortcut pipeline.
#[derive(Clone, Debug)]
pub struct CacheOptions {
    /// Eval cache root (the directory containing `git/`), not its parent.
    pub root: PathBuf,
    /// Refuse missing or poisoned cache objects without contacting the network.
    pub offline: bool,
    /// Explicitly permit a labelled full-tree fetch if blobless filtering is unsupported.
    pub allow_full_tree: bool,
}

impl CacheOptions {
    /// Resolve the product cache location without creating directories.
    pub fn from_env() -> anyhow::Result<Self> {
        let root = if let Some(root) = std::env::var_os("AIPERF_CACHE_DIR") {
            PathBuf::from(root).join("eval")
        } else if let Some(root) = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|root| root.is_absolute())
        {
            root.join("aiperf/eval")
        } else {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .filter(|root| root.is_absolute())
                .ok_or_else(|| anyhow::anyhow!("source cache needs AIPERF_CACHE_DIR, absolute XDG_CACHE_HOME or absolute HOME"))?
                .join(".cache/aiperf/eval")
        };
        Ok(Self {
            root,
            offline: false,
            allow_full_tree: false,
        })
    }
}

/// Per-URL accounting for one acquisition. Every source still passes lock verification.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceCacheReceipt {
    /// SHA-256 of the exact locked URL (no endpoint or credential in this receipt).
    pub url_sha256: String,
    /// Number of explicit fetch commands; a warm hit is exactly zero.
    pub fetch_commands: usize,
    /// Net on-disk Git object-file growth, including indexes/promisor markers; NOT wire bytes.
    pub received_object_bytes: u64,
    /// Whether a poisoned cache object store was replaced before acquisition.
    pub repaired: bool,
    /// Full-tree fallback was explicitly permitted and used (including on a warm hit).
    pub full_tree: bool,
}

#[cfg(unix)]
mod unix {
    use super::super::git_auth::{GitFetch, PreparedTransport};
    use super::*;
    use crate::model::wire::import::source_transport::HarborGitTransport;
    use anyhow::Context as _;
    use sha2::{Digest, Sha256};
    use std::{
        collections::{BTreeMap, BTreeSet},
        ffi::{CString, OsStr},
        fs::{File, OpenOptions},
        io::{Read, Seek, SeekFrom, Write},
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::{
                ffi::OsStrExt,
                fs::{MetadataExt, OpenOptionsExt},
                process::CommandExt,
            },
        },
        path::{Component, Path},
        process::{Command, Output, Stdio},
        thread::sleep,
        time::{Duration, Instant},
    };

    pub(super) const MAX_DIAGNOSTIC_BYTES: u64 = 16 * 1024 * 1024;
    pub const BARE_CONFIG: &[u8] =
        b"[core]\nrepositoryformatversion = 0\nbare = true\nfilemode = true\n";
    const SHA256_BARE_CONFIG: &[u8] = b"[core]\nrepositoryformatversion = 1\nbare = true\nfilemode = true\n[extensions]\nobjectformat = sha256\n";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ObjectFormat {
        Sha1,
        Sha256,
    }

    impl ObjectFormat {
        fn for_members(members: &BTreeMap<&str, BTreeSet<&str>>) -> anyhow::Result<Self> {
            let mut format = None;
            for revision in members.keys() {
                if !oid(revision) {
                    anyhow::bail!("source cache requires a full 40- or 64-hex commit ID");
                }
                let current = if revision.len() == 40 {
                    Self::Sha1
                } else {
                    Self::Sha256
                };
                if format.is_some_and(|format| format != current) {
                    anyhow::bail!(
                        "locked commits for one repository must use one Git object format"
                    );
                }
                format = Some(current);
            }
            format.ok_or_else(|| anyhow::anyhow!("source cache requires locked members"))
        }

        pub fn config(self) -> &'static [u8] {
            match self {
                Self::Sha1 => BARE_CONFIG,
                Self::Sha256 => SHA256_BARE_CONFIG,
            }
        }

        fn contains_oid(self, value: &str) -> bool {
            let width = match self {
                Self::Sha1 => 40,
                Self::Sha256 => 64,
            };
            value.len() == width && oid(value)
        }
    }

    pub fn acquire(
        url: &str,
        members: &BTreeMap<&str, BTreeSet<&str>>,
        options: &CacheOptions,
        credentials: Option<&HarborGitTransport>,
    ) -> anyhow::Result<(tempfile::TempDir, SourceCacheReceipt)> {
        validate_transport(url)?;
        let format = ObjectFormat::for_members(members)?;
        let started = Instant::now();
        let sanitized = crate::source::sanitized_url(url);
        tracing::info!(
            url = %sanitized,
            members = members.len(),
            "acquiring source repository cache"
        );
        let mut transport = GitFetch::new(url, credentials);
        let deadline = super::operation_deadline();
        let root = open_root(&options.root).with_context(|| format!(
        "cannot use source cache root {}; choose a real, owner-private directory without symlinked ancestors using AIPERF_CACHE_DIR or --cache-dir",
        options.root.display()
    ))?;
        let git = child_directory(&root, "git", true)?;
        let hash = format!("{:x}", Sha256::digest(url.as_bytes()));
        let _lock = lock_url(&git, &format!("{hash}.lock"), deadline)?;
        let name = format!("{hash}.git");
        let mut receipt = SourceCacheReceipt {
            url_sha256: hash,
            ..Default::default()
        };
        let mut stage = fresh_repository(format, deadline)?;
        let existing = child_directory(&git, &name, false);
        let mut has_existing = false;
        match existing {
            Ok(existing) => {
                has_existing = true;
                let result =
                    copy_cached(&existing, stage.path(), format, deadline).and_then(|full_tree| {
                        receipt.full_tree = full_tree;
                        fsck(stage.path(), deadline)
                    });
                match result {
                    Ok(()) => {
                        tracing::debug!(url = %sanitized, "source repository cache hit");
                    }
                    Err(error) => {
                        if options.offline {
                            return Err(error.context("--offline: source cache rejected (missing, unsafe or poisoned); re-acquisition required"));
                        }
                        tracing::warn!(
                            url = %sanitized,
                            error = %error,
                            "source cache repository rejected; repairing by re-fetch"
                        );
                        receipt.repaired = true;
                        receipt.full_tree = false;
                        stage = fresh_repository(format, deadline)?;
                    }
                }
            }
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) =>
            {
                tracing::debug!(url = %sanitized, "source repository cache miss");
            }
            Err(error) => return Err(error.context("unsafe source cache repository")),
        }
        if receipt.full_tree && !options.allow_full_tree {
            anyhow::bail!(
                "source cache contains an explicitly fetched full tree; pass --allow-full-tree to reuse it"
            );
        }
        let original_bytes = object_bytes(stage.path(), false)?;
        let mut needed = BTreeSet::new();
        for (revision, paths) in members {
            check_deadline(deadline)?;
            let revision = revision.to_ascii_lowercase();
            let has_commit = has_commit(stage.path(), &revision, deadline)?;
            let mut has_trees = has_commit;
            if has_commit {
                for path in paths {
                    // Git names the repository root with an empty tree path, not `.`.
                    let tree_path = if *path == "." { "" } else { *path };
                    let object = format!("{revision}:{tree_path}");
                    let result = run_git(
                        stage.path(),
                        &["ls-tree", "-r", "-z", &object],
                        None,
                        deadline,
                        None,
                    )?;
                    has_trees &= result.status.success();
                }
            }
            if !has_trees {
                require_online(options)?;
                receipt.repaired |= has_commit;
                fetch(
                    stage.path(),
                    &mut transport,
                    &[revision.as_str()],
                    format,
                    true,
                    options,
                    deadline,
                    &mut receipt,
                )?;
            }
            // Online conversion needs ancestor attributes/configuration. Offline
            // replay consumes captured bytes and must not require new conversion inputs.
            let mut dependencies = BTreeSet::new();
            if !options.offline {
                dependencies.extend([".gitattributes".to_owned(), ".lfsconfig".to_owned()]);
                for path in paths {
                    let mut parent = Path::new(path);
                    loop {
                        dependencies.insert(
                            parent
                                .join(".gitattributes")
                                .to_str()
                                .context("attribute path is not UTF-8")?
                                .to_owned(),
                        );
                        let Some(next) = parent.parent() else {
                            break;
                        };
                        parent = next;
                    }
                }
            }
            for path in dependencies {
                let attributes = run_git(
                    stage.path(),
                    &[
                        "--literal-pathspecs",
                        "ls-tree",
                        "-z",
                        &revision,
                        "--",
                        &path,
                    ],
                    None,
                    deadline,
                    None,
                )?;
                anyhow::ensure!(
                    attributes.status.success(),
                    "unable to inspect pinned conversion dependency"
                );
                for entry in attributes
                    .stdout
                    .split(|byte| *byte == 0)
                    .filter(|entry| !entry.is_empty())
                {
                    let header = entry
                        .split(|byte| *byte == b'\t')
                        .next()
                        .unwrap_or_default();
                    let fields = std::str::from_utf8(header)?
                        .split_whitespace()
                        .collect::<Vec<_>>();
                    anyhow::ensure!(
                        fields.len() == 3 && oid(fields[2]),
                        "invalid conversion dependency entry"
                    );
                    if matches!(fields[0], "100644" | "100755") && fields[1] == "blob" {
                        needed.insert(fields[2].to_owned());
                    }
                }
            }
            for path in paths {
                // Git names the repository root with an empty tree path, not `.`.
                let tree_path = if *path == "." { "" } else { *path };
                let object = format!("{revision}:{tree_path}");
                let listing = run_git(
                    stage.path(),
                    &["ls-tree", "-r", "-z", &object],
                    None,
                    deadline,
                    None,
                )?;
                if !listing.status.success() {
                    anyhow::bail!("locked member tree is unavailable in source cache");
                }
                for entry in listing.stdout.split(|b| *b == 0).filter(|e| !e.is_empty()) {
                    let header = entry.split(|b| *b == b'\t').next().unwrap_or_default();
                    let fields = std::str::from_utf8(header)?
                        .split_whitespace()
                        .collect::<Vec<_>>();
                    if fields.len() != 3
                        || !matches!(fields[0], "100644" | "100755" | "120000")
                        || fields[1] != "blob"
                        || !format.contains_oid(fields[2])
                    {
                        anyhow::bail!("locked member contains an unsupported Git entry");
                    }
                    needed.insert(fields[2].to_owned());
                }
            }
        }
        let missing = missing_blobs(stage.path(), &needed, deadline)?;
        if !missing.is_empty() {
            require_online(options)?;
            // Batching OIDs avoids per-blob TLS connections and argv-size dependence.
            for batch in missing.chunks(256) {
                let refs = batch.iter().map(String::as_str).collect::<Vec<_>>();
                fetch(
                    stage.path(),
                    &mut transport,
                    &refs,
                    format,
                    false,
                    options,
                    deadline,
                    &mut receipt,
                )?;
            }
            if !missing_blobs(stage.path(), &needed, deadline)?.is_empty() {
                anyhow::bail!("source fetch did not provide every locked member blob");
            }
        }
        // Follow configuration includes only through immutable Git paths. Git's
        // host --includes parser never sees an authored filename here.
        let mut pending = members
            .keys()
            .filter(|_| !options.offline)
            .map(|revision| (revision.to_ascii_lowercase(), PathBuf::from(".lfsconfig")))
            .collect::<Vec<_>>();
        let mut inspected = BTreeSet::new();
        while let Some((revision, path)) = pending.pop() {
            if !inspected.insert((revision.clone(), path.clone())) {
                continue;
            }
            let name = path.to_str().context("LFS dependency path is not UTF-8")?;
            let listing = run_git(
                stage.path(),
                &[
                    "--literal-pathspecs",
                    "ls-tree",
                    "-z",
                    &revision,
                    "--",
                    name,
                ],
                None,
                deadline,
                None,
            )?;
            anyhow::ensure!(
                listing.status.success(),
                "cannot inspect pinned LFS dependency"
            );
            let Some(entry) = listing
                .stdout
                .split(|byte| *byte == 0)
                .find(|entry| !entry.is_empty())
            else {
                continue;
            };
            let fields = std::str::from_utf8(
                entry
                    .split(|byte| *byte == b'\t')
                    .next()
                    .unwrap_or_default(),
            )?
            .split_whitespace()
            .collect::<Vec<_>>();
            anyhow::ensure!(
                fields.len() == 3 && oid(fields[2]),
                "invalid pinned LFS dependency"
            );
            if !matches!(fields[0], "100644" | "100755") || fields[1] != "blob" {
                continue;
            }
            let object = fields[2];
            if !missing_blobs(stage.path(), &BTreeSet::from([object.to_owned()]), deadline)?
                .is_empty()
            {
                require_online(options)?;
                fetch(
                    stage.path(),
                    &mut transport,
                    &[object],
                    format,
                    false,
                    options,
                    deadline,
                    &mut receipt,
                )?;
            }
            let blob = format!("{revision}:{name}");
            let config = run_git(
                stage.path(),
                &[
                    "config",
                    "--no-includes",
                    "--blob",
                    &blob,
                    "--null",
                    "--list",
                ],
                None,
                deadline,
                None,
            )?;
            // This graph walk conservatively includes inactive includeIf branches.
            // Only the producer, after condition matching, adjudicates authored config.
            if !config.status.success() {
                continue;
            }
            for record in config
                .stdout
                .split(|byte| *byte == 0)
                .filter(|entry| !entry.is_empty())
            {
                let Some(at) = record.iter().position(|byte| *byte == b'\n') else {
                    continue;
                };
                let Ok(key) = std::str::from_utf8(&record[..at]) else {
                    continue;
                };
                let key = key.to_ascii_lowercase();
                if key == "include.path" || key.starts_with("includeif.") && key.ends_with(".path")
                {
                    let Ok(value) = std::str::from_utf8(&record[at + 1..]) else {
                        continue;
                    };
                    if let Ok(path) = super::super::checkout::include_dependency(&path, value) {
                        pending.push((revision.clone(), path));
                    }
                }
            }
        }
        fsck(stage.path(), deadline)?;
        receipt.received_object_bytes =
            object_bytes(stage.path(), false)?.saturating_sub(original_bytes);
        if receipt.full_tree {
            // Through tracing, so a live dashboard shows it in its log pane
            // and replays it on the console once the screen is released.
            tracing::warn!(
                "explicit full-tree source cache fallback (net on-disk Git object-file growth, not wire bytes: {})",
                receipt.received_object_bytes
            );
        }
        if receipt.fetch_commands > 0 || !has_existing || receipt.repaired {
            publish(
                &git,
                &name,
                stage.path(),
                format,
                &receipt,
                has_existing,
                deadline,
            )?;
        }
        check_deadline(deadline)?;
        tracing::info!(
            url = %sanitized,
            elapsed_ms = started.elapsed().as_millis(),
            fetch_commands = receipt.fetch_commands,
            received_object_bytes = receipt.received_object_bytes,
            repaired = receipt.repaired,
            full_tree = receipt.full_tree,
            "source repository cache acquired"
        );
        Ok((stage, receipt))
    }

    fn require_online(options: &CacheOptions) -> anyhow::Result<()> {
        if options.offline {
            anyhow::bail!(
                "--offline: not cached: task source commits or member blobs; run once online or pass --repository URL=PATH"
            );
        }
        Ok(())
    }

    pub fn validate_transport(value: &str) -> anyhow::Result<()> {
        #[cfg(any(test, feature = "test-util"))]
        if value.starts_with("file:///") {
            return Ok(());
        }
        let transport = HarborGitTransport::parse(value)?;
        if transport.public_url() != value {
            anyhow::bail!("source cache requires a public URL and separate private credentials");
        }
        Ok(())
    }

    pub fn check_deadline(deadline: Instant) -> anyhow::Result<()> {
        if Instant::now() >= deadline {
            anyhow::bail!("source cache acquisition exceeded its wall-time bound");
        }
        Ok(())
    }

    /// Resolves a cache root to the absolute directory the opener walks.
    ///
    /// Relative input is joined to the process working directory and a literal `~` is not
    /// shell-expanded, so callers that report the root in a diagnostic name the directory
    /// actually searched. This is the only resolution point: `open_root` and the metadata
    /// cache both use it, and they cannot drift apart.
    pub fn absolute_root(path: &Path) -> anyhow::Result<std::path::PathBuf> {
        Ok(if path.is_absolute() {
            path.to_owned()
        } else {
            std::env::current_dir()?.join(path)
        })
    }

    pub fn open_root(path: &Path) -> anyhow::Result<File> {
        let absolute = absolute_root(path)?;
        let mut directory = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open("/")?;
        let components = absolute.components().collect::<Vec<_>>();
        for (index, component) in components.iter().enumerate() {
            match component {
                Component::RootDir => continue,
                Component::Normal(name) => {
                    directory = child_directory(&directory, name, true).map_err(|error| {
                        symlinked_ancestor(&absolute, &components[..=index], error)
                    })?;
                    let metadata = directory.metadata()?;
                    let is_root = index + 1 == components.len();
                    if metadata.mode() & 0o022 != 0 && metadata.mode() & 0o1000 == 0 {
                        // The root itself is never shared. A non-sticky shared
                        // ancestor (an emptyDir-mounted 0777 /tmp) is admitted
                        // on Linux only: this walk pins each directory by an
                        // O_NOFOLLOW descriptor and every later cache access is
                        // anchored through /proc/<pid>/fd, so renaming the
                        // ancestor's entries cannot redirect the opened root.
                        // macOS and other hosts re-resolve paths and refuse.
                        if is_root || !cfg!(target_os = "linux") {
                            anyhow::bail!(
                                "source cache directory (root or ancestor) is writable by group or others"
                            );
                        }
                        warn_shared_ancestor(
                            &components[..=index],
                            metadata.mode(),
                            metadata.uid(),
                        );
                    }
                    // macOS path-only consumers re-resolve the cache path (no
                    // procfs anchor), so another user's directory, whose
                    // entries that user could rename, is refused up front.
                    // SAFETY: geteuid has no preconditions.
                    #[cfg(target_os = "macos")]
                    if metadata.uid() != 0 && metadata.uid() != unsafe { libc::geteuid() } {
                        anyhow::bail!(
                            "source cache directory (root or ancestor) is owned by another user"
                        );
                    }
                    if is_root {
                        private_directory(&directory)?;
                    }
                }
                _ => anyhow::bail!("source cache root must have only normal path components"),
            }
        }
        private_directory(&directory)?;
        Ok(directory)
    }

    /// Labels an admitted non-sticky group- or other-writable cache ancestor,
    /// once per ancestor path per process (every cache access re-walks the
    /// root), so the weaker-than-sticky condition is never silent.
    fn warn_shared_ancestor(walked: &[Component<'_>], mode: u32, owner_uid: u32) {
        static WARNED: std::sync::Mutex<BTreeSet<PathBuf>> = std::sync::Mutex::new(BTreeSet::new());
        let ancestor: PathBuf = walked.iter().collect();
        let first = WARNED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(ancestor.clone());
        if first {
            tracing::warn!(
                ancestor = %ancestor.display(),
                mode = %format!("{:o}", mode & 0o7777),
                owner_uid,
                "source cache ancestor is writable by group or others without the sticky bit; \
                 admitted on Linux because the cache is pinned by no-follow descriptors and \
                 reached only through /proc/<pid>/fd anchors, but other local users can rename \
                 entries in it (set the sticky bit, or choose --cache-dir / AIPERF_CACHE_DIR \
                 under owner-private ancestors)"
            );
        }
    }

    /// Names the symlinked component and its real path when the no-follow
    /// walk stopped at a symlink (macOS `/tmp` and `/var` are symlinks into
    /// `/private`); any other failure passes through.
    fn symlinked_ancestor(
        absolute: &Path,
        walked: &[Component<'_>],
        error: anyhow::Error,
    ) -> anyhow::Error {
        let link: PathBuf = walked.iter().collect();
        if !link
            .symlink_metadata()
            .is_ok_and(|metadata| metadata.file_type().is_symlink())
        {
            return error;
        }
        // Diagnostic only: the walk itself never follows the link.
        match std::fs::canonicalize(&link) {
            Ok(real) => anyhow::anyhow!(
                "{} is a symlink; pass its real path {} instead",
                link.display(),
                real.join(absolute.strip_prefix(&link).unwrap_or(Path::new("")))
                    .display()
            ),
            Err(_) => anyhow::anyhow!("{} is a symlink", link.display()),
        }
    }

    pub fn child_directory(
        parent: &File,
        name: impl AsRef<OsStr>,
        create: bool,
    ) -> anyhow::Result<File> {
        let name = CString::new(name.as_ref().as_bytes())?;
        let mut created = false;
        if create {
            // SAFETY: a pinned live directory and a NUL-terminated single name.
            if unsafe { libc::mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o700) } < 0 {
                let error = std::io::Error::last_os_error();
                if error.kind() != std::io::ErrorKind::AlreadyExists {
                    return Err(error.into());
                }
            } else {
                created = true;
            }
        }
        // SAFETY: the returned descriptor has one owner; no symlinks are followed.
        let fd = unsafe {
            libc::openat(
                parent.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: openat returned this nonnegative descriptor with unique ownership.
        let directory = unsafe { File::from_raw_fd(fd) };
        if created {
            use std::os::unix::fs::PermissionsExt;
            private_directory(&directory)?;
            directory.set_permissions(std::fs::Permissions::from_mode(0o700))?;
        }
        Ok(directory)
    }

    fn private_directory(directory: &File) -> anyhow::Result<()> {
        let metadata = directory.metadata()?;
        // SAFETY: geteuid has no preconditions.
        if metadata.uid() != unsafe { libc::geteuid() } || metadata.mode() & 0o077 != 0 {
            anyhow::bail!("source cache directories must be owner-private (0700)");
        }
        Ok(())
    }

    pub fn fd_path(file: &File) -> std::io::Result<PathBuf> {
        super::super::pinned_dir::anchored_path(file)
    }

    pub fn lock_url(directory: &File, name: &str, deadline: Instant) -> anyhow::Result<File> {
        private_directory(directory)?;
        let name = CString::new(name)?;
        // SAFETY: the opened regular file is pinned below an owner-private directory.
        let fd = unsafe {
            libc::openat(
                directory.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDWR
                    | libc::O_CREAT
                    | libc::O_NOFOLLOW
                    | libc::O_CLOEXEC
                    | libc::O_NONBLOCK,
                0o600,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: openat returned this nonnegative descriptor with unique ownership.
        let file = unsafe { File::from_raw_fd(fd) };
        check_file(&file, Some(0))?;
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        loop {
            // SAFETY: file owns the live regular-file descriptor through lock custody.
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
                return Ok(file);
            }
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::EWOULDBLOCK) {
                return Err(error.into());
            }
            #[cfg(any(test, feature = "test-util"))]
            if let Some(marker) = std::env::var_os("AIPERF_CACHE_LOCK_BLOCKED") {
                std::fs::write(marker, b"blocked")?;
            }
            check_deadline(deadline).context("source cache lock is busy")?;
            sleep(Duration::from_millis(25));
        }
    }

    fn check_file(file: &File, maximum: Option<u64>) -> anyhow::Result<()> {
        let metadata = file.metadata()?;
        // SAFETY: geteuid has no preconditions.
        if !metadata.is_file()
            || metadata.nlink() != 1
            || metadata.uid() != unsafe { libc::geteuid() }
            || metadata.mode() & 0o022 != 0
            || maximum.is_some_and(|maximum| metadata.len() > maximum)
        {
            anyhow::bail!("source cache file is unsafe or exceeds its byte bound");
        }
        Ok(())
    }

    fn open_file(directory: &File, name: &OsStr, maximum: Option<u64>) -> anyhow::Result<File> {
        let name = CString::new(name.as_bytes())?;
        // SAFETY: a pinned live directory and a NUL-terminated single name; the leaf is not followed.
        let fd = unsafe {
            libc::openat(
                directory.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: openat returned this nonnegative descriptor with unique ownership.
        let file = unsafe { File::from_raw_fd(fd) };
        check_file(&file, maximum)?;
        Ok(file)
    }

    pub fn fresh_repository(
        format: ObjectFormat,
        deadline: Instant,
    ) -> anyhow::Result<tempfile::TempDir> {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()?;
        let object_format = match format {
            ObjectFormat::Sha1 => "--object-format=sha1",
            ObjectFormat::Sha256 => "--object-format=sha256",
        };
        let output = run_git(
            directory.path(),
            &[
                "init",
                "--bare",
                "--quiet",
                "--template=",
                object_format,
                ".",
            ],
            None,
            deadline,
            None,
        )?;
        if !output.status.success() {
            anyhow::bail!("unable to initialize source object repository");
        }
        write_private_file(&directory.path().join("config"), format.config())?;
        Ok(directory)
    }

    fn write_private_file(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(path)?;
        let metadata = file.metadata()?;
        // SAFETY: geteuid has no preconditions; these files belong to trusted private stages.
        if !metadata.is_file()
            || metadata.nlink() != 1
            || metadata.uid() != unsafe { libc::geteuid() }
        {
            anyhow::bail!("source cache output must be an owned single-link regular file");
        }
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        file.set_len(0)?;
        file.write_all(bytes)?;
        Ok(())
    }

    fn oid(value: &str) -> bool {
        matches!(value.len(), 40 | 64) && value.bytes().all(|byte| byte.is_ascii_hexdigit())
    }

    pub fn read_cache_bytes(file: &mut File, maximum: u64) -> anyhow::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        Read::by_ref(file)
            .take(maximum + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > maximum {
            anyhow::bail!("source cache file grew beyond its byte bound");
        }
        Ok(bytes)
    }

    fn copy_cached(
        source: &File,
        destination: &Path,
        format: ObjectFormat,
        deadline: Instant,
    ) -> anyhow::Result<bool> {
        private_directory(source)?;
        let mut provenance_file = open_file(source, OsStr::new("cache.json"), Some(4096))?;
        let provenance = read_cache_bytes(&mut provenance_file, 4096)?;
        let receipt: SourceCacheReceipt = serde_json::from_slice(&provenance)?;
        let objects = child_directory(source, "objects", false)?;
        copy_objects(&objects, &destination.join("objects"), "", format, deadline)?;
        match open_file(source, OsStr::new("shallow"), Some(1024 * 1024)) {
            Ok(mut file) => {
                let bytes = read_cache_bytes(&mut file, 1024 * 1024)?;
                if !std::str::from_utf8(&bytes)?
                    .lines()
                    .all(|id| format.contains_oid(id))
                {
                    anyhow::bail!("source cache shallow boundary is invalid");
                }
                write_private_file(&destination.join("shallow"), &bytes)?;
            }
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) => {}
            Err(error) => return Err(error),
        }
        Ok(receipt.full_tree)
    }

    fn copy_objects(
        source: &File,
        destination: &Path,
        prefix: &str,
        format: ObjectFormat,
        deadline: Instant,
    ) -> anyhow::Result<()> {
        private_directory(source)?;
        for entry in std::fs::read_dir(fd_path(source)?)? {
            check_deadline(deadline)?;
            let entry = entry?;
            let name = entry.file_name();
            let name_text = name
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("invalid cache object filename"))?;
            if prefix.is_empty()
                && (name_text == "pack"
                    || name_text == "info"
                    || (name_text.len() == 2
                        && name_text
                            .bytes()
                            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())))
            {
                let child = child_directory(source, &name, false)?;
                std::fs::create_dir_all(destination.join(&name))?;
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(
                    destination.join(&name),
                    std::fs::Permissions::from_mode(0o700),
                )?;
                copy_objects(
                    &child,
                    &destination.join(&name),
                    name_text,
                    format,
                    deadline,
                )?;
                continue;
            }
            let is_loose =
                prefix.len() == 2 && format.contains_oid(&format!("{prefix}{name_text}"));
            let is_pack = prefix == "pack"
                && name_text
                    .strip_prefix("pack-")
                    .and_then(|v| v.split_once('.'))
                    .is_some_and(|(id, ext)| {
                        format.contains_oid(id)
                            && matches!(ext, "pack" | "idx" | "promisor" | "rev")
                    });
            if !is_loose && !is_pack {
                anyhow::bail!(
                    "source cache contains unsafe objects (alternates and auxiliary routing refused)"
                );
            }
            let mut file = open_file(source, &name, None)?;
            // Pin the opened object's length, not a corpus policy ceiling. Copying
            // streams to private disk and rejects growth or shrinkage afterward.
            let expected = file.metadata()?.len();
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(destination.join(&name))?;
            use std::os::unix::fs::PermissionsExt;
            output.set_permissions(std::fs::Permissions::from_mode(0o600))?;
            copy_exact_object(&mut file, &mut output, expected, deadline)?;
        }
        Ok(())
    }

    pub fn copy_exact_object(
        file: &mut File,
        output: &mut impl Write,
        expected: u64,
        deadline: Instant,
    ) -> anyhow::Result<()> {
        let mut reader = Read::by_ref(file).take(expected);
        let mut copied = 0;
        let mut buffer = [0; 8192];
        loop {
            check_deadline(deadline)?;
            let count = reader.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            output.write_all(&buffer[..count])?;
            copied += count as u64;
        }
        if copied != expected || file.read(&mut [0; 1])? != 0 {
            anyhow::bail!("source cache object changed during bounded read");
        }
        Ok(())
    }

    pub fn fsck(repository: &Path, deadline: Instant) -> anyhow::Result<()> {
        let output = run_git(
            repository,
            &[
                "-c",
                "remote.cache.promisor=true",
                "fsck",
                "--full",
                "--no-reflogs",
                "--no-dangling",
            ],
            None,
            deadline,
            None,
        )?;
        if !output.status.success() {
            anyhow::bail!("source cache Git object integrity verification failed");
        }
        Ok(())
    }

    fn has_commit(repository: &Path, revision: &str, deadline: Instant) -> anyhow::Result<bool> {
        if !oid(revision) {
            anyhow::bail!("source cache requires a full 40- or 64-hex commit ID");
        }
        let output = run_git(
            repository,
            &["cat-file", "-t", revision],
            None,
            deadline,
            None,
        )?;
        Ok(output.status.success() && output.stdout.trim_ascii() == b"commit")
    }

    pub fn missing_blobs(
        repository: &Path,
        blobs: &BTreeSet<String>,
        deadline: Instant,
    ) -> anyhow::Result<Vec<String>> {
        let input = blobs.iter().map(|s| format!("{s}\n")).collect::<String>();
        let output = run_git(
            repository,
            &["cat-file", "--batch-check=%(objectname) %(objecttype)"],
            Some(input.as_bytes()),
            deadline,
            None,
        )?;
        if !output.status.success() {
            anyhow::bail!("cannot inspect cached member blobs");
        }
        let lines = std::str::from_utf8(&output.stdout)?
            .lines()
            .collect::<Vec<_>>();
        if lines.len() != blobs.len() {
            anyhow::bail!("incomplete cached member blob listing");
        }
        let mut missing = Vec::new();
        for (id, line) in blobs.iter().zip(lines) {
            if line == format!("{id} missing") {
                missing.push(id.clone());
            } else if line != format!("{id} blob") {
                anyhow::bail!("unexpected cached member object type");
            }
        }
        Ok(missing)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fetch(
        repository: &Path,
        transport: &mut GitFetch<'_>,
        refs: &[&str],
        format: ObjectFormat,
        commit: bool,
        options: &CacheOptions,
        deadline: Instant,
        receipt: &mut SourceCacheReceipt,
    ) -> anyhow::Result<()> {
        let input = refs.iter().map(|s| format!("{s}\n")).collect::<String>();
        for attempt in 0..3 {
            check_deadline(deadline)?;
            let authority = transport.prepare(deadline)?;
            let mut args = vec![
                "fetch",
                "--no-tags",
                "--no-auto-maintenance",
                "--no-write-fetch-head",
                "--stdin",
            ];
            if commit {
                // Re-send trees even if the commit exists but a promised tree was lost.
                args.extend(["--depth=1", "--refetch"]);
            }
            if !receipt.full_tree {
                args.push("--filter=blob:none");
            }
            args.extend(["--", authority.url()]);
            receipt.fetch_commands += 1;
            let result = run_git(
                repository,
                &args,
                Some(input.as_bytes()),
                deadline,
                Some(FetchAuthority {
                    allow_full_tree: options.allow_full_tree,
                    auth: authority,
                }),
            );
            // Filtered fetch persists promisor routing even for a literal URL. Git 2.39
            // then treats an absent blob probe as a fatal lazy-fetch refusal. Restore
            // trusted routing before availability reads or the next explicit retry.
            write_private_file(&repository.join("config"), format.config())?;
            let output = result?;
            let error = String::from_utf8_lossy(&output.stderr).to_ascii_lowercase();
            let unsupported = error.contains("filtering not recognized")
                || error.contains("does not support filter");
            if unsupported {
                if !options.allow_full_tree {
                    anyhow::bail!(
                        "Git server does not support blobless filtering; use --repository URL=PATH or explicitly pass --allow-full-tree"
                    );
                }
                receipt.full_tree = true;
                tracing::warn!(url_sha256 = %receipt.url_sha256, "Git server requires a full-tree fetch; acquisition receipt records the fallback");
            }
            if output.status.success() {
                return Ok(());
            }
            if unsupported {
                continue;
            }
            let transient = [
                "could not resolve",
                "failed to connect",
                "timed out",
                "connection reset",
                "http 429",
                "error: 429",
                "error: 500",
                "error: 502",
                "error: 503",
                "error: 504",
            ]
            .iter()
            .any(|s| error.contains(s));
            if !transient || attempt == 2 {
                anyhow::bail!(
                    "exact locked source fetch failed (transport unavailable or server rejected pinned objects)"
                );
            }
            let delay = Duration::from_secs(1 << attempt);
            if Instant::now() + delay >= deadline {
                anyhow::bail!("source fetch backoff exceeds wall-time bound");
            }
            // A stalled or throttled fetch must be visible as it happens; the
            // server diagnostic text is not logged (it can name the authority).
            tracing::info!(
                attempt = attempt + 1,
                max_attempts = 3_u32,
                backoff_ms = delay.as_millis(),
                reason = "transient git fetch failure",
                "source cache fetch retrying"
            );
            sleep(delay);
        }
        anyhow::bail!("source fetch retries exhausted")
    }

    pub fn object_metadata(
        entry: &std::fs::DirEntry,
        live_fetch: bool,
    ) -> anyhow::Result<Option<std::fs::Metadata>> {
        match entry.metadata() {
            Ok(metadata) => Ok(Some(metadata)),
            // Git may rename or remove temporary pack files during a live traversal.
            // Stable pre/post-fetch accounting and hostile-cache reads remain strict.
            Err(error) if live_fetch && error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn object_bytes(repository: &Path, live_fetch: bool) -> anyhow::Result<u64> {
        fn visit(path: &Path, live_fetch: bool) -> anyhow::Result<u64> {
            let entries = match std::fs::read_dir(path) {
                Ok(entries) => entries,
                Err(error) if live_fetch && error.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(0);
                }
                Err(error) => return Err(error.into()),
            };
            let mut total = 0_u64;
            for entry in entries {
                let entry = entry?;
                let Some(metadata) = object_metadata(&entry, live_fetch)? else {
                    continue;
                };
                total = total
                    .checked_add(if metadata.is_dir() {
                        visit(&entry.path(), live_fetch)?
                    } else {
                        metadata.len()
                    })
                    .ok_or_else(|| anyhow::anyhow!("object byte counter overflow"))?;
            }
            Ok(total)
        }
        visit(&repository.join("objects"), live_fetch)
    }

    pub fn read_at_bounded(file: &File, limit: u64) -> anyhow::Result<Vec<u8>> {
        use std::os::unix::fs::FileExt;
        let size = file.metadata()?.len();
        if size > limit {
            anyhow::bail!("source Git output exceeded its bound");
        }
        let mut bytes = vec![0; size as usize];
        let mut offset = 0;
        while offset < bytes.len() {
            let count = file.read_at(&mut bytes[offset..], offset as u64)?;
            if count == 0 {
                bytes.truncate(offset);
                break;
            }
            offset += count;
        }
        Ok(bytes)
    }

    #[derive(Clone, Copy)]
    pub struct FetchAuthority<'a> {
        allow_full_tree: bool,
        auth: &'a PreparedTransport,
    }

    pub fn run_git(
        repository: &Path,
        args: &[&str],
        input: Option<&[u8]>,
        deadline: Instant,
        fetching: Option<FetchAuthority<'_>>,
    ) -> anyhow::Result<Output> {
        check_deadline(deadline)?;
        let mut stdin = tempfile::tempfile()?;
        stdin.write_all(input.unwrap_or_default())?;
        stdin.seek(SeekFrom::Start(0))?;
        let mut stdout = tempfile::tempfile()?;
        let mut stderr = tempfile::tempfile()?;
        // The transport wrapper hook must also apply when this crate is built as
        // a dependency of another crate's test binary (debug assertions on):
        // `#[cfg(test)]` is only set for this crate's own test build, so gating
        // on it alone left cross-crate tests (e.g. aiperf shortcut source
        // tests) driving the real Git transport.
        #[cfg(any(test, debug_assertions, feature = "test-util"))]
        let program = std::env::var_os("AIPERF_CACHE_TEST_GIT").unwrap_or_else(|| "git".into());
        #[cfg(not(any(test, debug_assertions, feature = "test-util")))]
        let program = OsStr::new("git");
        let mut command = Command::new(program);
        command.arg("-C").arg(repository).args([
            "-c",
            "protocol.allow=never",
            "-c",
            "protocol.https.allow=always",
            "-c",
            "protocol.http.allow=always",
            "-c",
            "protocol.ssh.allow=always",
            "-c",
            "protocol.git.allow=always",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "gc.auto=0",
            "-c",
            "maintenance.auto=false",
            "-c",
            "fetch.fsckObjects=true",
            "-c",
            "transfer.fsckObjects=true",
            "-c",
            "http.lowSpeedLimit=1",
            "-c",
            "http.lowSpeedTime=30",
        ]);
        // Test transports rewrite fixture URLs to `file://`; keep the file
        // protocol allowed exactly where the wrapper hook above can apply.
        #[cfg(any(test, debug_assertions, feature = "test-util"))]
        command.args(["-c", "protocol.file.allow=always"]);
        command.args(args);
        super::super::isolate_git(&mut command);
        if let Some(fetching) = fetching {
            fetching.auth.apply(&mut command);
        }
        // Diagnostic-classified transport failures must not depend on the caller's locale.
        command.env("LC_ALL", "C").env("LANGUAGE", "C");
        command
            .process_group(0)
            .stdin(Stdio::from(stdin))
            .stdout(Stdio::from(stdout.try_clone()?))
            .stderr(Stdio::from(stderr.try_clone()?));
        let mut child = command.spawn()?;
        let result = (|| -> anyhow::Result<_> {
            loop {
                check_deadline(deadline)?;
                if stderr.metadata()?.len() > MAX_DIAGNOSTIC_BYTES {
                    anyhow::bail!("source Git command exceeded its diagnostic bound");
                }
                if let Some(fetching) = fetching
                    && !fetching.allow_full_tree
                {
                    let bytes = read_at_bounded(&stderr, MAX_DIAGNOSTIC_BYTES)?;
                    let text = String::from_utf8_lossy(&bytes).to_ascii_lowercase();
                    if text.contains("filtering not recognized")
                        || text.contains("does not support filter")
                    {
                        anyhow::bail!(
                            "Git server does not support blobless filtering; use --repository URL=PATH or explicitly pass --allow-full-tree"
                        );
                    }
                }
                if let Some(status) = child.try_wait()? {
                    return Ok(status);
                }
                sleep(Duration::from_millis(10));
            }
        })();
        // Kill the group on every terminal path: a reaped/signalled Git leader may
        // leave transport helpers alive, still writing to the private stage or output.
        // SAFETY: the child was launched in its own process group; the signal targets that group.
        unsafe {
            libc::kill(-(child.id() as i32), libc::SIGKILL);
        }
        let _ = child.wait();
        let status = result?;
        stdout.seek(SeekFrom::Start(0))?;
        stderr.seek(SeekFrom::Start(0))?;
        // Git and its transport group have settled. Metadata scales with the
        // selected tree; retain exactly this opened spool's measured length.
        let expected = stdout.metadata()?.len();
        let out = read_measured_metadata(&mut stdout, expected)?;
        let mut err = Vec::new();
        stderr
            .take(MAX_DIAGNOSTIC_BYTES + 1)
            .read_to_end(&mut err)?;
        if err.len() as u64 > MAX_DIAGNOSTIC_BYTES {
            anyhow::bail!("source Git diagnostics exceeded their bound");
        }
        Ok(Output {
            status,
            stdout: out,
            stderr: err,
        })
    }

    pub fn read_measured_metadata(file: &mut File, expected: u64) -> anyhow::Result<Vec<u8>> {
        let length = usize::try_from(expected).context("source Git metadata length")?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .context("source Git metadata allocation")?;
        Read::by_ref(file).take(expected).read_to_end(&mut bytes)?;
        if bytes.len() != length || file.read(&mut [0; 1])? != 0 {
            anyhow::bail!("source Git metadata changed after its opened measurement");
        }
        Ok(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn publish(
        parent: &File,
        name: &str,
        source: &Path,
        format: ObjectFormat,
        receipt: &SourceCacheReceipt,
        existed: bool,
        deadline: Instant,
    ) -> anyhow::Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let prefix = format!(".quarantine-{name}-");
        // Retention is relative to this invocation's actual object bytes, not a
        // corpus ceiling. Discard older quarantine before creating another stage.
        let maximum = object_bytes(source, false)?;
        prune_quarantines(parent, &prefix, 0, 0, deadline)?;
        let staging = tempfile::Builder::new()
            .prefix(&prefix)
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir_in(fd_path(parent)?)?;
        let objects = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(source.join("objects"))?;
        // Git creates object directories as 0755 inside an owner-private staging root.
        // Tighten their modes before the shared no-follow copy validates custody.
        private_object_modes(&source.join("objects"), deadline)?;
        std::fs::create_dir(staging.path().join("objects"))?;
        std::fs::set_permissions(
            staging.path().join("objects"),
            std::fs::Permissions::from_mode(0o700),
        )?;
        copy_objects(
            &objects,
            &staging.path().join("objects"),
            "",
            format,
            deadline,
        )?;
        private_object_modes(&staging.path().join("objects"), deadline)?;
        if source.join("shallow").exists() {
            std::fs::copy(source.join("shallow"), staging.path().join("shallow"))?;
            std::fs::set_permissions(
                staging.path().join("shallow"),
                std::fs::Permissions::from_mode(0o600),
            )?;
        }
        write_private_file(
            &staging.path().join("cache.json"),
            &serde_json::to_vec(receipt)?,
        )?;
        // Preserve the advertised bare layout; these routing files are never copied on a hit.
        std::fs::create_dir(staging.path().join("refs"))?;
        std::fs::set_permissions(
            staging.path().join("refs"),
            std::fs::Permissions::from_mode(0o700),
        )?;
        write_private_file(&staging.path().join("HEAD"), b"ref: refs/heads/cache\n")?;
        write_private_file(&staging.path().join("config"), format.config())?;
        sync_tree(staging.path(), deadline)?;
        let destination = fd_path(parent)?.join(name);
        if existed {
            let staged_name = staging
                .path()
                .file_name()
                .ok_or_else(|| anyhow::anyhow!("invalid cache staging name"))?;
            atomic_exchange(parent, staged_name, OsStr::new(name), || {})?;
            // The stage now holds hostile old input: do not let TempDir's unbounded drop remove it.
            let _old = staging.keep();
        } else {
            std::fs::rename(staging.path(), destination)?;
        }
        parent.sync_all()?;
        prune_quarantines(parent, &prefix, 2, maximum, deadline)?;
        parent.sync_all()?;
        check_deadline(deadline)
    }

    pub fn atomic_exchange(
        parent: &File,
        staged: &OsStr,
        live: &OsStr,
        after_exchange: impl FnOnce(),
    ) -> anyhow::Result<()> {
        let staged = CString::new(staged.as_bytes())?;
        let live = CString::new(live.as_bytes())?;
        // Atomic exchange preserves the canonical entry across process death.
        super::super::pinned_dir::exchange_at(parent, &staged, &live)
            .map_err(atomic_exchange_error)?;
        after_exchange();
        Ok(())
    }

    pub fn atomic_exchange_error(error: std::io::Error) -> anyhow::Error {
        if super::super::pinned_dir::is_unsupported_exchange(&error) {
            anyhow::Error::new(error).context("source cache filesystem does not support atomic exchange; previous cache retained; select a local filesystem supporting it (Linux renameat2 RENAME_EXCHANGE, macOS renameatx_np RENAME_SWAP) using AIPERF_CACHE_DIR or --cache-dir")
        } else {
            anyhow::Error::new(error)
                .context("source cache atomic exchange failed; previous cache retained")
        }
    }

    fn quarantine_usage(directory: &File, deadline: Instant) -> anyhow::Result<u64> {
        quarantine_usage_at(directory, deadline, 0)
    }

    fn quarantine_usage_at(
        directory: &File,
        deadline: Instant,
        depth: usize,
    ) -> anyhow::Result<u64> {
        if depth > 32 {
            anyhow::bail!("quarantine depth ceiling exceeded");
        }
        let metadata = directory.metadata()?;
        // SAFETY: geteuid has no preconditions.
        if metadata.uid() != unsafe { libc::geteuid() } {
            anyhow::bail!("unsafe quarantine directory");
        }
        // Rejected cache permissions are expected here. Quarantine is never input to Git;
        // inspect only owned directories through no-follow FDs beneath the private root.
        let mut bytes = 0_u64;
        for entry in std::fs::read_dir(fd_path(directory)?)? {
            check_deadline(deadline)?;
            let entry = entry?;
            let metadata = std::fs::symlink_metadata(entry.path())?;
            let size = if metadata.is_dir() {
                quarantine_usage_at(
                    &child_directory(directory, entry.file_name(), false)?,
                    deadline,
                    depth + 1,
                )?
            } else {
                metadata.len()
            };
            bytes = bytes
                .checked_add(size)
                .ok_or_else(|| anyhow::anyhow!("quarantine byte accounting overflow"))?;
        }
        Ok(bytes)
    }

    fn remove_quarantine(parent: &File, name: &OsStr, deadline: Instant) -> anyhow::Result<()> {
        check_deadline(deadline)?;
        let path = fd_path(parent)?.join(name);
        let metadata = std::fs::symlink_metadata(&path)?;
        let name = CString::new(name.as_bytes())?;
        let flags = if metadata.is_dir() {
            let child = child_directory(parent, OsStr::from_bytes(name.as_bytes()), false)?;
            for entry in std::fs::read_dir(fd_path(&child)?)? {
                remove_quarantine(&child, &entry?.file_name(), deadline)?;
            }
            libc::AT_REMOVEDIR
        } else {
            0
        };
        // SAFETY: unlinkat never follows a leaf symlink; recursive paths use pinned no-follow FDs.
        if unsafe { libc::unlinkat(parent.as_raw_fd(), name.as_ptr(), flags) } < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(())
    }

    pub fn prune_quarantines(
        parent: &File,
        prefix: &str,
        max_count: usize,
        max_bytes: u64,
        deadline: Instant,
    ) -> anyhow::Result<()> {
        private_directory(parent)?;
        let mut entries = Vec::new();
        for entry in std::fs::read_dir(fd_path(parent)?)? {
            check_deadline(deadline)?;
            let entry = entry?;
            if !entry.file_name().to_string_lossy().starts_with(prefix) {
                continue;
            }
            let directory = child_directory(parent, entry.file_name(), false)?;
            let metadata = directory.metadata()?;
            entries.push((
                metadata.mtime(),
                metadata.mtime_nsec(),
                entry.file_name(),
                quarantine_usage(&directory, deadline)?,
            ));
        }
        // Oldest first, with a stable name tie-breaker for identical timestamps.
        entries.sort_by(|a, b| (&a.0, &a.1, &a.2).cmp(&(&b.0, &b.1, &b.2)));
        let mut count = entries.len();
        let mut bytes = entries.iter().try_fold(0_u64, |total, e| {
            total
                .checked_add(e.3)
                .ok_or_else(|| anyhow::anyhow!("quarantine byte accounting overflow"))
        })?;
        for (_, _, name, size) in entries {
            if count <= max_count && bytes <= max_bytes {
                break;
            }
            remove_quarantine(parent, &name, deadline)?;
            count -= 1;
            bytes -= size;
        }
        Ok(())
    }

    pub fn private_object_modes(path: &Path, deadline: Instant) -> anyhow::Result<()> {
        use std::os::unix::fs::PermissionsExt;
        check_deadline(deadline)?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))?;
        for entry in std::fs::read_dir(path)? {
            check_deadline(deadline)?;
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                private_object_modes(&entry.path(), deadline)?;
            } else {
                std::fs::set_permissions(entry.path(), std::fs::Permissions::from_mode(0o600))?;
            }
        }
        check_deadline(deadline)
    }

    pub fn sync_tree(path: &Path, deadline: Instant) -> anyhow::Result<()> {
        sync_tree_with(path, deadline, &File::sync_all)
    }

    pub fn sync_tree_with(
        path: &Path,
        deadline: Instant,
        sync: &impl Fn(&File) -> std::io::Result<()>,
    ) -> anyhow::Result<()> {
        check_deadline(deadline)?;
        for entry in std::fs::read_dir(path)? {
            check_deadline(deadline)?;
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                sync_tree_with(&entry.path(), deadline, sync)?;
            } else {
                sync(&File::open(entry.path())?)?;
                check_deadline(deadline)?;
            }
        }
        sync(&File::open(path)?)?;
        check_deadline(deadline)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        fn members(revision: &str) -> BTreeMap<&str, BTreeSet<&str>> {
            BTreeMap::from([(revision, BTreeSet::from(["task"]))])
        }

        /// Linux pins the walk and anchors every later access through procfs,
        /// so a shared non-sticky ancestor is admitted (with a warning); the
        /// root itself stays owner-private and symlinked ancestors stay refused.
        #[cfg(target_os = "linux")]
        #[test]
        fn linux_root_walk_admits_a_shared_non_sticky_ancestor_but_not_a_shared_root() {
            use std::os::unix::fs::PermissionsExt;
            let base = tempfile::tempdir().unwrap();
            std::fs::set_permissions(base.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
            let shared = base.path().join("shared");
            std::fs::create_dir(&shared).unwrap();
            std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o777)).unwrap();
            let mode = std::fs::metadata(&shared).unwrap().permissions().mode();
            assert_eq!(
                mode & 0o7777,
                0o777,
                "the ancestor is non-sticky and shared"
            );

            let root = open_root(&shared.join("cache")).unwrap();
            let metadata = root.metadata().unwrap();
            assert_eq!(metadata.mode() & 0o7777, 0o700);
            // SAFETY: geteuid has no preconditions.
            assert_eq!(metadata.uid(), unsafe { libc::geteuid() });
            // An existing owner-private root below the shared ancestor reopens.
            open_root(&shared.join("cache")).unwrap();

            let exposed = shared.join("exposed");
            std::fs::create_dir(&exposed).unwrap();
            for mode in [0o777, 0o770, 0o707, 0o1777] {
                std::fs::set_permissions(&exposed, std::fs::Permissions::from_mode(mode)).unwrap();
                let error = open_root(&exposed).unwrap_err();
                assert!(
                    error.to_string().contains("writable by group or others")
                        || error.to_string().contains("owner-private"),
                    "{mode:o}: {error:#}"
                );
            }
            std::fs::set_permissions(&exposed, std::fs::Permissions::from_mode(0o750)).unwrap();
            assert!(
                open_root(&exposed)
                    .unwrap_err()
                    .to_string()
                    .contains("owner-private")
            );

            let target = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(target.path(), shared.join("link")).unwrap();
            let error = open_root(&shared.join("link/cache")).unwrap_err();
            assert!(error.to_string().contains("is a symlink"), "{error:#}");
            assert_eq!(std::fs::read_dir(target.path()).unwrap().count(), 0);
        }
        #[test]
        fn network_transport_admission_preserves_ssh_identity_and_refuses_helpers() {
            for url in [
                "https://host/repo.git",
                "http://127.0.0.1:8000/repo.git",
                "ssh://git@host:2222/repo.git",
                "git://host/repo.git",
                "git@host:repo.git",
                "host:repo.git",
                "git@[::1]:repo.git",
            ] {
                validate_transport(url).unwrap();
            }
            for url in [
                "ext::sh -c untrusted",
                "ssh+git://host/repo.git",
                "ftp://host/repo.git",
                "./repository",
                "/local/repository",
                "../host:repository",
                "-host:repository",
                "user@-host:repository",
                "ssh://host/",
                "https://host/repo.git?token=secret",
                "git@host:repository\ncommand",
            ] {
                assert!(validate_transport(url).is_err(), "{url}");
            }
        }

        #[test]
        fn cache_requires_one_valid_object_format_for_each_locked_repository() {
            for revision in [
                "a".repeat(40),
                "A".repeat(40),
                "b".repeat(64),
                "B".repeat(64),
            ] {
                let format = ObjectFormat::for_members(&members(&revision)).unwrap();
                assert!(format.contains_oid(&revision));
                assert!(!format.contains_oid(&"a".repeat(if revision.len() == 40 {
                    64
                } else {
                    40
                })));
            }
            for revision in ["a".repeat(39), "g".repeat(40), "main".to_owned()] {
                assert!(ObjectFormat::for_members(&members(&revision)).is_err());
            }
            let sha1 = "a".repeat(40);
            let sha256 = "b".repeat(64);
            assert!(
                ObjectFormat::for_members(&BTreeMap::from([
                    (sha1.as_str(), BTreeSet::from(["task"])),
                    (sha256.as_str(), BTreeSet::from(["task"])),
                ]))
                .is_err()
            );
        }

        #[test]
        fn unsupported_atomic_exchange_has_an_actionable_refusal() {
            for code in [libc::EINVAL, libc::ENOSYS, libc::EOPNOTSUPP] {
                let message = format!(
                    "{:#}",
                    atomic_exchange_error(std::io::Error::from_raw_os_error(code))
                );
                assert!(message.contains("does not support atomic exchange"));
                assert!(message.contains("previous cache retained"));
                assert!(message.contains("AIPERF_CACHE_DIR") && message.contains("--cache-dir"));
            }
            assert!(
                !atomic_exchange_error(std::io::Error::from_raw_os_error(libc::EACCES))
                    .to_string()
                    .contains("does not support")
            );
        }
    }
}

#[cfg(unix)]
pub(super) use unix::{absolute_root, acquire, open_root};

#[cfg(not(unix))]
pub(crate) fn acquire(
    _: &str,
    _: &std::collections::BTreeMap<&str, std::collections::BTreeSet<&str>>,
    options: &CacheOptions,
    _: Option<&crate::model::wire::import::source_transport::HarborGitTransport>,
) -> anyhow::Result<(tempfile::TempDir, SourceCacheReceipt)> {
    anyhow::bail!(
        "persistent source cache at {} requires Unix no-follow custody; map every task repository to a local clone instead (--repository URL=PATH on `eval run` and `eval dataset`; for `eval replay`, in the recorded run's stored `dataset.repositories`) or run on Linux or macOS (--offline={} and --allow-full-tree={} have no effect here)",
        options.root.display(),
        options.offline,
        options.allow_full_tree,
    )
}

/// Explicit operations owned by the real cache, for integration custody proof.
#[cfg(all(unix, any(test, feature = "test-util")))]
#[doc(hidden)]
pub mod integration_support {
    pub use super::unix::{
        BARE_CONFIG, FetchAuthority, ObjectFormat, acquire, atomic_exchange, atomic_exchange_error,
        check_deadline, child_directory, copy_exact_object, fd_path, fetch, fresh_repository, fsck,
        lock_url, missing_blobs, object_bytes, object_metadata, open_root, private_object_modes,
        prune_quarantines, publish, read_at_bounded, read_cache_bytes, read_measured_metadata,
        run_git, sync_tree, sync_tree_with, validate_transport,
    };
    pub use crate::source::git_auth::{GitFetch, PreparedTransport};
    pub const WALL: std::time::Duration = super::WALL;
    pub fn operation_deadline() -> std::time::Instant {
        super::operation_deadline()
    }
}
