// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Immutable source locations and native source acquisition.

#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::{
    fs::{self, OpenOptions},
    io::{BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
};

use tempfile::{NamedTempFile, tempdir};

use super::{AcquiredSource, source_snapshot::SourceTreeSnapshot};
use crate::model::wire::import::HarborImportError;

mod git_links;

/// An immutable Harbor-compatible package source reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HarborSource {
    /// A package supplied from a caller-controlled local source location.
    Local(String),
    /// A package at a pinned Git revision.
    PinnedGit {
        /// Local Git repository containing the package.
        repository: String,
        /// Full immutable Git object identifier.
        revision: String,
        /// Repository-relative package file path.
        package_path: String,
    },
    /// An immutable registry package reference.
    Registry(String),
}

impl HarborSource {
    /// Creates a nonempty local source reference.
    pub fn local(location: impl Into<String>) -> Result<Self, HarborImportError> {
        let location = location.into();
        if location.trim().is_empty() {
            return Err(HarborImportError::InvalidSource("local location"));
        }
        Ok(Self::Local(location))
    }

    /// Creates a source reference pinned to one Git commit and package path.
    pub fn pinned_git(
        repository: impl Into<String>,
        revision: impl Into<String>,
        package_path: impl Into<String>,
    ) -> Result<Self, HarborImportError> {
        let repository = repository.into();
        let revision = revision.into();
        let package_path = package_path.into();
        if repository.trim().is_empty() || repository.starts_with('-') || repository.contains('\0')
        {
            return Err(HarborImportError::InvalidSource("Git repository"));
        }
        // The oracle accepts full 40- or 64-hex object ids of either case.
        if !matches!(revision.len(), 40 | 64)
            || !revision.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(HarborImportError::InvalidSource("Git revision"));
        }
        // Package paths normalize like the oracle's GitTaskId path
        // (`normalize_git_task_path`): repository-relative,
        // empty and `.` segments dropped, `..` resolved lexically and refused when
        // it would escape the repository. A registry member at the repository root
        // (path ".") reaches here as "./task.toml" and names "task.toml".
        if package_path.contains('\0') || package_path.starts_with('/') {
            return Err(HarborImportError::InvalidSource("Git package path"));
        }
        let mut segments = Vec::new();
        for segment in package_path.split('/') {
            match segment {
                "" | "." => {}
                ".." => {
                    if segments.pop().is_none() {
                        return Err(HarborImportError::InvalidSource("Git package path"));
                    }
                }
                segment => segments.push(segment),
            }
        }
        if segments.is_empty() {
            return Err(HarborImportError::InvalidSource("Git package path"));
        }
        let package_path = segments.join("/");
        Ok(Self::PinnedGit {
            repository,
            revision,
            package_path,
        })
    }

    /// Returns the stable source location key passed to an acquirer.
    pub fn location(&self) -> &str {
        match self {
            Self::Local(location) | Self::Registry(location) => location,
            Self::PinnedGit { repository, .. } => repository,
        }
    }
}

/// Copies source package bytes into the native importer without provider coupling.
pub trait SourceAcquirer {
    /// Acquires the exact source bytes identified by a source reference.
    fn acquire(&self, source: &HarborSource) -> Result<Vec<u8>, HarborImportError>;

    /// Acquires an owned artifact detached from its caller-controlled source.
    fn acquire_artifact(&self, source: &HarborSource) -> Result<AcquiredSource, HarborImportError> {
        self.acquire(source).map(AcquiredSource::file)
    }
}

// Task manifests are ordinarily small; 64 MiB leaves ample room for inline data
// while bounding both the private spool and the decoded package buffer.
const MAX_PACKAGE_BYTES: u64 = 64 * 1024 * 1024;

/// Native local-file and pinned-Git source acquisition.
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeSourceAcquirer;

impl SourceAcquirer for NativeSourceAcquirer {
    fn acquire(&self, source: &HarborSource) -> Result<Vec<u8>, HarborImportError> {
        match source {
            HarborSource::Local(location) => {
                let path = Path::new(location);
                let package = if path.is_dir() {
                    let json = path.join("task.json");
                    if json.is_file() {
                        json
                    } else {
                        path.join("task.toml")
                    }
                } else {
                    path.to_path_buf()
                };
                read_local_file(&package)
            }
            HarborSource::PinnedGit {
                repository,
                revision,
                package_path,
            } => acquire_git_file(repository, revision, package_path),
            HarborSource::Registry(reference) => Err(HarborImportError::Unavailable(format!(
                "offline native source acquirer cannot fetch registry reference {reference:?}"
            ))),
        }
    }

    fn acquire_artifact(&self, source: &HarborSource) -> Result<AcquiredSource, HarborImportError> {
        if let HarborSource::Local(location) = source {
            let root = Path::new(location);
            if root.is_dir() {
                let (tree, root_name) = SourceTreeSnapshot::capture_with_root_name(root)?;
                let primary_path = if tree.contains_file("task.json") {
                    "task.json"
                } else {
                    "task.toml"
                };
                return AcquiredSource::tree(primary_path, tree)
                    .map(|source| source.with_local_root_name(root_name));
            }
        }
        if let HarborSource::PinnedGit {
            repository,
            revision,
            package_path,
        } = source
            && (package_path.ends_with("/task.toml") || package_path == "task.toml")
        {
            return acquire_git_task_tree(repository, revision, package_path, |_, _| Ok(()));
        }
        self.acquire(source).map(AcquiredSource::file)
    }
}

fn git_command(repository: &str) -> Command {
    let mut command = Command::new("git");
    // An explicit repository/commit must not be redirected by ambient object/config variables.
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("GIT_") {
            command.env_remove(key);
        }
    }
    command
        .arg("-C")
        .arg(repository)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_NO_REPLACE_OBJECTS", "1")
        .env("GIT_NO_LAZY_FETCH", "1");
    command
}

fn verify_git_commit(repository: &str, revision: &str) -> Result<(), HarborImportError> {
    let result = git_command(repository)
        .args(["cat-file", "-t", revision])
        .stderr(Stdio::null())
        .output()
        .map_err(|error| HarborImportError::Unavailable(format!("{repository}: {error}")))?;
    if !result.status.success() || result.stdout.trim_ascii() != b"commit" {
        return Err(HarborImportError::InvalidSource("Git commit object"));
    }
    Ok(())
}

fn acquire_git_file(
    repository: &str,
    revision: &str,
    package_path: &str,
) -> Result<Vec<u8>, HarborImportError> {
    verify_git_commit(repository, revision)?;
    let object = format!("{revision}:{package_path}");
    let mut child = git_command(repository)
        .arg("show")
        .arg(object)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| HarborImportError::Unavailable(format!("{repository}: {error}")))?;
    let stdout = child.stdout.take().ok_or_else(|| {
        HarborImportError::Unavailable("could not capture pinned Git package file".to_owned())
    })?;
    let mut output = NamedTempFile::new().map_err(git_file_error)?;
    if let Err(error) = copy_package_stream(stdout, output.as_file_mut()) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(error);
    }
    if !child.wait().map_err(git_file_error)?.success() {
        return Err(HarborImportError::Unavailable(format!(
            "{repository}@{revision}:{package_path}: git show failed"
        )));
    }
    read_package_spool(output.as_file_mut())
}

fn read_local_file(package: &Path) -> Result<Vec<u8>, HarborImportError> {
    let mut source = open_regular_local_file(package)?;
    let mut temporary = NamedTempFile::new().map_err(git_file_error)?;
    copy_package_stream(&mut source, temporary.as_file_mut())?;
    read_package_spool(temporary.as_file_mut())
}

#[cfg(unix)]
fn open_regular_local_file(package: &Path) -> Result<fs::File, HarborImportError> {
    let source = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(package)
        .map_err(|error| {
            HarborImportError::Unavailable(format!("{}: {error}", package.display()))
        })?;
    let metadata = source.metadata().map_err(|error| {
        HarborImportError::Unavailable(format!("{}: {error}", package.display()))
    })?;
    if !metadata.file_type().is_file() {
        return Err(HarborImportError::Unavailable(format!(
            "{}: package source is not a regular file",
            package.display()
        )));
    }
    Ok(source)
}

#[cfg(not(unix))]
fn open_regular_local_file(package: &Path) -> Result<fs::File, HarborImportError> {
    Err(HarborImportError::Unavailable(format!(
        "secure local source acquisition requires a Unix host: {}",
        package.display()
    )))
}

/// Materializes pinned Git blobs, applies an owning source provider's hydration,
/// then expands contained links and captures all content identities. The callback
/// receives only original regular-file paths; symlink blobs are never hydration targets.
pub fn acquire_git_tree_with(
    source: &HarborSource,
    hydrate: impl FnOnce(&Path, &[&Path]) -> Result<(), HarborImportError>,
) -> Result<AcquiredSource, HarborImportError> {
    let HarborSource::PinnedGit {
        repository,
        revision,
        package_path,
    } = source
    else {
        return Err(HarborImportError::InvalidSource("pinned Git tree required"));
    };
    if package_path != "task.toml" && !package_path.ends_with("/task.toml") {
        return Err(HarborImportError::InvalidSource("Git task tree manifest"));
    }
    acquire_git_task_tree(repository, revision, package_path, hydrate)
}

fn acquire_git_task_tree(
    repository: &str,
    revision: &str,
    package_path: &str,
    hydrate: impl FnOnce(&Path, &[&Path]) -> Result<(), HarborImportError>,
) -> Result<AcquiredSource, HarborImportError> {
    verify_git_commit(repository, revision)?;
    let task_root = package_path.strip_suffix("/task.toml").unwrap_or_default();
    let object = if task_root.is_empty() {
        revision.to_owned()
    } else {
        format!("{revision}:{task_root}")
    };
    let mut child = git_command(repository)
        .args(["ls-tree", "--full-tree", "-r", "-t", "-z", &object])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| HarborImportError::Unavailable(format!("{repository}: {error}")))?;
    let mut listing = NamedTempFile::new().map_err(git_tree_error)?;
    let stdout = child.stdout.take().ok_or_else(|| {
        HarborImportError::Unavailable("could not enumerate pinned Git task tree".to_owned())
    })?;
    if let Err(error) = copy_file_stream(stdout, listing.as_file_mut()) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(error);
    }
    if !child.wait().map_err(git_tree_error)?.success() {
        return Err(HarborImportError::Unavailable(format!(
            "{repository}@{revision}:{package_path}: git ls-tree failed"
        )));
    }
    listing
        .as_file_mut()
        .seek(SeekFrom::Start(0))
        .map_err(git_tree_error)?;
    let mut bytes = Vec::new();
    listing
        .as_file_mut()
        .read_to_end(&mut bytes)
        .map_err(git_tree_error)?;
    let entries = parse_git_tree_listing(&bytes)?;
    let directory = tempdir().map_err(git_tree_error)?;
    materialize_git_blobs(repository, &entries, directory.path())?;
    let regular = entries
        .iter()
        .filter(|entry| !entry.is_directory && !entry.is_symlink)
        .map(|entry| entry.path.as_path())
        .collect::<Vec<_>>();
    hydrate(directory.path(), &regular)?;
    let expanded = if entries.iter().any(|entry| entry.is_symlink) {
        let expanded = tempdir().map_err(git_tree_error)?;
        git_links::materialize(&entries, directory.path(), expanded.path())?;
        Some(expanded)
    } else {
        None
    };
    let tree = SourceTreeSnapshot::capture(
        expanded
            .as_ref()
            .map_or(directory.path(), |tree| tree.path()),
    )?;
    AcquiredSource::tree("task.toml", tree)
}

struct GitTreeEntry {
    path: PathBuf,
    object: String,
    mode: u32,
    is_directory: bool,
    is_symlink: bool,
}

fn parse_git_tree_listing(listing: &[u8]) -> Result<Vec<GitTreeEntry>, HarborImportError> {
    if !listing.is_empty() && listing.last() != Some(&0) {
        return Err(HarborImportError::InvalidPackage(
            "incomplete Git tree listing".to_owned(),
        ));
    }
    let mut entries = Vec::new();
    for record in listing.split_inclusive(|byte| *byte == 0) {
        let record = std::str::from_utf8(&record[..record.len() - 1]).map_err(|_| {
            HarborImportError::InvalidPackage("Git tree paths must be UTF-8".to_owned())
        })?;
        let (header, path) = record.split_once('\t').ok_or_else(|| {
            HarborImportError::InvalidPackage("invalid Git tree listing".to_owned())
        })?;
        let fields = header.split(' ').collect::<Vec<_>>();
        // Git object ids are 40 hex digits for SHA-1 repositories and 64 for
        // SHA-256 repositories, matching the oracle's `_GIT_COMMIT_RE` forms.
        if fields.len() != 3
            || !matches!(fields[2].len(), 40 | 64)
            || !fields[2].bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(HarborImportError::InvalidPackage(
                "invalid Git tree object".to_owned(),
            ));
        }
        let (mode, is_directory, is_symlink) = match (fields[0], fields[1]) {
            ("040000", "tree") => (0o755, true, false),
            ("100644", "blob") => (0o644, false, false),
            ("100755", "blob") => (0o755, false, false),
            // Retain link targets as regular bytes; never create host symlinks.
            ("120000", "blob") => (0o644, false, true),
            _ => {
                return Err(HarborImportError::InvalidPackage(
                    "pinned Git task tree contains a submodule or special entry".to_owned(),
                ));
            }
        };
        if path
            .split('/')
            .any(|component| component.is_empty() || component == "." || component == "..")
        {
            return Err(HarborImportError::InvalidPackage(
                "pinned Git task tree contains an invalid entry path".to_owned(),
            ));
        }
        let path = Path::new(path);
        if path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
        {
            return Err(HarborImportError::InvalidPackage(
                "pinned Git task tree contains an invalid entry path".to_owned(),
            ));
        }
        entries.push(GitTreeEntry {
            path: path.to_owned(),
            object: fields[2].to_owned(),
            mode,
            is_directory,
            is_symlink,
        });
    }
    Ok(entries)
}

fn materialize_git_blobs(
    repository: &str,
    entries: &[GitTreeEntry],
    destination: &Path,
) -> Result<(), HarborImportError> {
    // Raw batch reads bypass committed, local and global archive export attributes.
    let mut child = git_command(repository)
        .args(["cat-file", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(git_tree_error)?;
    let result = (|| {
        let mut input = child
            .stdin
            .take()
            .ok_or_else(|| git_tree_error("missing Git input"))?;
        let mut output = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| git_tree_error("missing Git output"))?,
        );
        for entry in entries {
            let target = destination.join(&entry.path);
            if entry.is_directory {
                fs::create_dir_all(&target).map_err(git_tree_error)?;
                set_path_mode(&target, entry.mode).map_err(git_tree_error)?;
                continue;
            }
            writeln!(input, "{}", entry.object).map_err(git_tree_error)?;
            input.flush().map_err(git_tree_error)?;
            let mut header = Vec::new();
            Read::by_ref(&mut output)
                .take(128)
                .read_until(b'\n', &mut header)
                .map_err(git_tree_error)?;
            let header = std::str::from_utf8(&header).map_err(git_tree_error)?;
            let fields = header
                .strip_suffix('\n')
                .ok_or_else(|| git_tree_error("invalid Git blob header"))?
                .split(' ')
                .collect::<Vec<_>>();
            if fields.len() != 3 || fields[0] != entry.object || fields[1] != "blob" {
                return Err(git_tree_error("unexpected Git blob response"));
            }
            let size = fields[2].parse::<u64>().map_err(git_tree_error)?;
            // Link targets remain inert regular bytes until namespace expansion.
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&target)
                .map_err(git_tree_error)?;
            let copied = std::io::copy(&mut Read::by_ref(&mut output).take(size), &mut file)
                .map_err(git_tree_error)?;
            if copied != size {
                return Err(git_tree_error("incomplete Git blob response"));
            }
            set_path_mode(&target, entry.mode).map_err(git_tree_error)?;
            let mut separator = [0_u8];
            output.read_exact(&mut separator).map_err(git_tree_error)?;
            if separator != *b"\n" {
                return Err(git_tree_error("incomplete Git blob response"));
            }
        }
        drop(input);
        if !child.wait().map_err(git_tree_error)?.success() {
            return Err(git_tree_error("git cat-file failed"));
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    result
}

#[cfg(unix)]
fn set_path_mode(path: &Path, mode: u32) -> std::io::Result<()> {
    fs::set_permissions(path, fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
fn set_path_mode(_: &Path, _: u32) -> std::io::Result<()> {
    Ok(())
}

/// Streams a direct package to private temporary storage, refusing overflow rather
/// than returning a truncated package. One extra byte distinguishes overflow from
/// an exact-limit package.
fn copy_package_stream(
    source: impl Read,
    destination: &mut fs::File,
) -> Result<(), HarborImportError> {
    let copied = std::io::copy(&mut source.take(MAX_PACKAGE_BYTES + 1), destination)
        .map_err(git_file_error)?;
    if copied > MAX_PACKAGE_BYTES {
        return Err(package_too_large());
    }
    Ok(())
}

/// Reads a private package spool with the same ceiling as its streaming copy.
fn read_package_spool(spool: &mut fs::File) -> Result<Vec<u8>, HarborImportError> {
    spool.seek(SeekFrom::Start(0)).map_err(git_file_error)?;
    let mut bytes = Vec::new();
    spool
        .take(MAX_PACKAGE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(git_file_error)?;
    if bytes.len() as u64 > MAX_PACKAGE_BYTES {
        return Err(package_too_large());
    }
    Ok(bytes)
}

fn package_too_large() -> HarborImportError {
    HarborImportError::InvalidPackage(format!(
        "package file exceeds the {MAX_PACKAGE_BYTES}-byte (64 MiB) limit"
    ))
}

/// Streams a Git tree listing without imposing the direct-package byte ceiling.
fn copy_file_stream(
    mut source: impl Read,
    destination: &mut fs::File,
) -> Result<(), HarborImportError> {
    std::io::copy(&mut source, destination).map_err(git_file_error)?;
    Ok(())
}

fn git_tree_error(error: impl std::fmt::Display) -> HarborImportError {
    HarborImportError::Unavailable(format!("could not retain pinned Git task tree: {error}"))
}

fn git_file_error(error: impl std::fmt::Display) -> HarborImportError {
    HarborImportError::Unavailable(format!("could not retain package file: {error}"))
}

#[cfg(test)]
mod tests {
    use std::{process::Command, sync::mpsc, thread, time::Duration};

    use super::{
        HarborSource, NativeSourceAcquirer, SourceAcquirer, parse_git_tree_listing, read_local_file,
    };

    fn git(repository: &std::path::Path, args: &[&str]) -> String {
        let result = Command::new("git")
            .arg("-C")
            .arg(repository)
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        String::from_utf8(result.stdout).unwrap().trim().to_owned()
    }

    #[test]
    fn pinned_git_source_rejects_option_like_repositories_and_nul_arguments() {
        let revision = "a".repeat(40);
        for repository in ["--upload-pack=malicious", "repository\0suffix"] {
            assert_eq!(
                HarborSource::pinned_git(repository, &revision, "task/task.toml"),
                Err(crate::model::wire::import::HarborImportError::InvalidSource("Git repository")),
            );
        }
        assert_eq!(
            HarborSource::pinned_git("repository", &revision, "task/\0task.toml"),
            Err(crate::model::wire::import::HarborImportError::InvalidSource("Git package path")),
        );
    }

    #[test]
    fn pinned_git_accepts_oracle_commit_id_forms() {
        // `_GIT_COMMIT_RE` in the oracle: 40- or 64-digit hex,
        // either case. Everything else is not a full pinned object id.
        for revision in ["A".repeat(40), "b".repeat(64), "0F".repeat(20)] {
            assert!(
                HarborSource::pinned_git("repository", &revision, "task/task.toml").is_ok(),
                "{revision:?}"
            );
        }
        for revision in [
            "main".to_owned(),
            "g".repeat(40),
            "a".repeat(39),
            "a".repeat(41),
            "a".repeat(65),
        ] {
            assert_eq!(
                HarborSource::pinned_git("repository", &revision, "task/task.toml"),
                Err(crate::model::wire::import::HarborImportError::InvalidSource("Git revision")),
                "{revision:?}"
            );
        }
    }

    #[test]
    fn pinned_git_normalizes_oracle_package_path_forms() {
        let revision = "a".repeat(40);
        // Oracle GitTaskId normalization: contained `..` and
        // `.` resolve lexically, and the repository root's manifest is addressable
        // (a registry member at path "." arrives as "./task.toml").
        for (authored, expected) in [
            ("./task.toml", "task.toml"),
            ("task/./task.toml", "task/task.toml"),
            ("task//task.toml", "task/task.toml"),
            ("task/../task/task.toml", "task/task.toml"),
        ] {
            let source = HarborSource::pinned_git("repository", &revision, authored)
                .expect("normalizable path");
            let HarborSource::PinnedGit { package_path, .. } = source else {
                panic!("pinned_git must produce a pinned Git source");
            };
            assert_eq!(package_path, expected, "{authored:?}");
        }
        for invalid in [
            "../task.toml",
            "task/../../task.toml",
            "/absolute/task.toml",
            "",
        ] {
            assert_eq!(
                HarborSource::pinned_git("repository", &revision, invalid),
                Err(
                    crate::model::wire::import::HarborImportError::InvalidSource(
                        "Git package path"
                    )
                ),
                "{invalid:?}"
            );
        }
    }

    #[test]
    fn pinned_git_acquisition_requires_a_commit_and_ignores_replace_objects() {
        let root = tempfile::tempdir().unwrap();
        let repository = root.path();
        git(repository, &["init"]);
        git(repository, &["config", "user.name", "Native Eval"]);
        git(
            repository,
            &["config", "user.email", "eval@example.invalid"],
        );
        let task = repository.join("task");
        std::fs::create_dir(&task).unwrap();
        std::fs::write(task.join("task.toml"), b"original").unwrap();
        git(repository, &["add", "task"]);
        git(
            repository,
            &["-c", "commit.gpgsign=false", "commit", "-m", "original"],
        );
        let original = git(repository, &["rev-parse", "HEAD"]);
        let blob = git(repository, &["rev-parse", "HEAD:task/task.toml"]);
        std::fs::write(task.join("task.toml"), b"replacement").unwrap();
        git(repository, &["add", "task"]);
        git(
            repository,
            &["-c", "commit.gpgsign=false", "commit", "-m", "replacement"],
        );
        let replacement = git(repository, &["rev-parse", "HEAD"]);
        git(repository, &["replace", &original, &replacement]);
        let location = repository.to_string_lossy();
        let file =
            HarborSource::pinned_git(location.as_ref(), &original, "task/task.toml").unwrap();
        let tree = NativeSourceAcquirer.acquire_artifact(&file).unwrap();
        assert_eq!(tree.primary_bytes(), b"original");
        let bytes = NativeSourceAcquirer.acquire(&file).unwrap();
        assert_eq!(bytes, b"original");
        let noncommit =
            HarborSource::pinned_git(location.as_ref(), &blob, "task/task.toml").unwrap();
        assert!(matches!(
            NativeSourceAcquirer.acquire_artifact(&noncommit),
            Err(crate::model::wire::import::HarborImportError::InvalidSource("Git commit object"))
        ));
        assert!(matches!(
            NativeSourceAcquirer.acquire(&noncommit),
            Err(crate::model::wire::import::HarborImportError::InvalidSource("Git commit object"))
        ));
    }

    #[test]
    fn pinned_tree_reads_raw_blobs_despite_committed_and_local_export_attributes() {
        let root = tempfile::tempdir().unwrap();
        let repository = root.path();
        git(repository, &["init"]);
        git(repository, &["config", "user.name", "Native Eval"]);
        git(
            repository,
            &["config", "user.email", "eval@example.invalid"],
        );
        let task = repository.join("task");
        std::fs::create_dir(&task).unwrap();
        std::fs::write(task.join("task.toml"), b"pinned manifest").unwrap();
        std::fs::write(task.join("gold.txt"), b"synthetic private bytes").unwrap();
        std::fs::write(task.join("note.txt"), b"$Format:%H$").unwrap();
        std::fs::write(
            task.join(".gitattributes"),
            b"gold.txt export-ignore\nnote.txt export-subst\n",
        )
        .unwrap();
        git(repository, &["add", "task"]);
        git(
            repository,
            &[
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-m",
                "pinned attributes",
            ],
        );
        let commit = git(repository, &["rev-parse", "HEAD"]);
        let source = HarborSource::pinned_git(
            repository.to_string_lossy().as_ref(),
            &commit,
            "task/task.toml",
        )
        .unwrap();
        let first = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
        let materialized = tempfile::tempdir().unwrap();
        first.materialize_into(materialized.path()).unwrap();
        assert_eq!(
            std::fs::read(materialized.path().join("gold.txt")).unwrap(),
            b"synthetic private bytes"
        );
        assert_eq!(
            std::fs::read(materialized.path().join("note.txt")).unwrap(),
            b"$Format:%H$"
        );
        assert_eq!(first.source_usage().1, 4);
        std::fs::write(
            repository.join(".git/info/attributes"),
            b"task.toml export-ignore\ngold.txt export-ignore\n",
        )
        .unwrap();
        let second = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
        assert_eq!(second.source_digest(), first.source_digest());
        assert_eq!(second.source_usage(), first.source_usage());
        assert_eq!(second.primary_bytes(), b"pinned manifest");
        let nested =
            HarborSource::pinned_git(task.to_string_lossy().as_ref(), &commit, "task/task.toml")
                .unwrap();
        assert_eq!(
            NativeSourceAcquirer
                .acquire_artifact(&nested)
                .unwrap()
                .source_digest(),
            first.source_digest()
        );
    }

    #[test]
    fn local_file_acquisition_rejects_a_fifo_without_blocking() {
        let temporary = tempfile::tempdir().unwrap();
        let fifo = temporary.path().join("task.json");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            sender.send(read_local_file(&fifo)).unwrap();
        });

        let result = receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("local task acquisition must not block on a FIFO");
        assert!(matches!(
            result,
            Err(crate::model::wire::import::HarborImportError::Unavailable(
                _
            ))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn direct_package_acquisition_accepts_a_large_but_plausible_file() {
        let root = tempfile::tempdir().unwrap();
        let bytes = format!("{{\"padding\":\"{}\"}}", "x".repeat(1024 * 1024)).into_bytes();
        std::fs::write(root.path().join("task.json"), &bytes).unwrap();
        let location = root.path().to_string_lossy();
        let source = HarborSource::local(location.as_ref()).unwrap();

        let acquired = NativeSourceAcquirer.acquire(&source).unwrap();

        assert_eq!(acquired, bytes);
    }

    #[cfg(unix)]
    #[test]
    fn direct_package_acquisition_accepts_the_exact_byte_limit() {
        let root = tempfile::tempdir().unwrap();
        let package = root.path().join("task.json");
        std::fs::File::create(&package)
            .unwrap()
            .set_len(super::MAX_PACKAGE_BYTES)
            .unwrap();
        let location = root.path().to_string_lossy();
        let source = HarborSource::local(location.as_ref()).unwrap();

        let acquired = NativeSourceAcquirer.acquire(&source).unwrap();

        assert_eq!(acquired.len() as u64, super::MAX_PACKAGE_BYTES);
        assert!(acquired.iter().all(|byte| *byte == 0));
    }

    #[cfg(unix)]
    #[test]
    fn direct_package_acquisition_refuses_oversized_local_and_git_files() {
        let root = tempfile::tempdir().unwrap();
        let package = root.path().join("task.json");
        std::fs::File::create(&package)
            .unwrap()
            .set_len(super::MAX_PACKAGE_BYTES + 1)
            .unwrap();
        let location = root.path().to_string_lossy();
        let local = HarborSource::local(location.as_ref()).unwrap();
        let local_error = NativeSourceAcquirer.acquire(&local).unwrap_err();

        git(root.path(), &["init"]);
        git(root.path(), &["config", "user.name", "Native Eval"]);
        git(
            root.path(),
            &["config", "user.email", "eval@example.invalid"],
        );
        git(root.path(), &["add", "task.json"]);
        git(
            root.path(),
            &["-c", "commit.gpgsign=false", "commit", "-m", "oversized"],
        );
        let commit = git(root.path(), &["rev-parse", "HEAD"]);
        let pinned = HarborSource::pinned_git(location.as_ref(), &commit, "task.json").unwrap();
        let git_error = NativeSourceAcquirer.acquire(&pinned).unwrap_err();

        for error in [local_error, git_error] {
            assert!(matches!(
                &error,
                crate::model::wire::import::HarborImportError::InvalidPackage(_)
            ));
            assert_eq!(
                error.to_string(),
                "invalid Harbor package: package file exceeds the 67108864-byte (64 MiB) limit"
            );
        }
    }

    #[test]
    fn pinned_git_listing_accepts_link_entries_and_unbounded_entry_counts() {
        let oid = "a".repeat(40);
        let link = format!("120000 blob {oid}\tdata/alias.txt\0");
        let entries = parse_git_tree_listing(link.as_bytes()).expect("link entry");
        assert_eq!(entries.len(), 1);
        assert!(entries[0].is_symlink);
        assert!(!entries[0].is_directory);

        let mut many = String::new();
        for index in 0..20_000 {
            many.push_str(&format!("100644 blob {oid}\tfile-{index:05}\0"));
        }
        assert_eq!(
            parse_git_tree_listing(many.as_bytes())
                .expect("entry counts are not capped")
                .len(),
            20_000
        );
    }

    #[test]
    fn pinned_git_listing_rejects_submodules_and_noncanonical_paths() {
        let oid = "a".repeat(40);
        for record in [
            format!("160000 commit {oid}\tsubmodule\0"),
            format!("100644 blob {oid}\t../outside\0"),
            format!("100644 blob {oid}\tdir/./alias\0"),
            format!("100644 blob {oid}\tdir//alias\0"),
            format!("100644 blob {oid}\t/absolute\0"),
            format!("100644 blob {oid}\tmissing-terminator"),
        ] {
            assert!(
                parse_git_tree_listing(record.as_bytes()).is_err(),
                "{record:?}"
            );
        }
    }

    #[cfg(unix)]
    fn git_repo_with_task(
        files: &[(&str, &[u8])],
        links: &[(&str, &str)],
    ) -> (tempfile::TempDir, String) {
        let root = tempfile::tempdir().unwrap();
        let repository = root.path();
        git(repository, &["init"]);
        git(repository, &["config", "user.name", "Native Eval"]);
        git(
            repository,
            &["config", "user.email", "eval@example.invalid"],
        );
        let task = repository.join("task");
        std::fs::create_dir(&task).unwrap();
        for (path, bytes) in files {
            let target = task.join(path);
            std::fs::create_dir_all(target.parent().unwrap()).unwrap();
            std::fs::write(target, bytes).unwrap();
        }
        for (path, target_text) in links {
            let link = task.join(path);
            std::fs::create_dir_all(link.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(target_text, link).unwrap();
        }
        git(repository, &["add", "task"]);
        git(
            repository,
            &["-c", "commit.gpgsign=false", "commit", "-m", "links"],
        );
        let commit = git(repository, &["rev-parse", "HEAD"]);
        (root, commit)
    }

    #[cfg(unix)]
    fn acquire(
        root: &std::path::Path,
        commit: &str,
    ) -> Result<super::AcquiredSource, crate::model::wire::import::HarborImportError> {
        let source =
            HarborSource::pinned_git(root.to_string_lossy().as_ref(), commit, "task/task.toml")
                .unwrap();
        NativeSourceAcquirer.acquire_artifact(&source)
    }

    /// Oracle-derived from `_materialize_task_tree`: contained
    /// relative links are replaced by copies of their resolved targets.
    #[cfg(unix)]
    #[test]
    fn pinned_tree_materializes_contained_relative_links_like_the_oracle() {
        let (root, commit) = git_repo_with_task(
            &[
                ("task.toml", b"manifest"),
                ("data/real.txt", b"real bytes"),
                ("env/nested/inner.txt", b"inner"),
            ],
            &[
                ("alias.txt", "data/real.txt"),
                ("shared", "data"),
                ("nested/deep-link.txt", "../data/real.txt"),
                ("nested/dir-link", "../env"),
                ("chain.txt", "alias.txt"),
            ],
        );

        let acquired = acquire(root.path(), &commit).expect("contained links materialize");
        assert_eq!(acquired.read("task.toml").unwrap(), b"manifest");
        assert_eq!(acquired.read("alias.txt").unwrap(), b"real bytes");
        assert_eq!(acquired.read("shared/real.txt").unwrap(), b"real bytes");
        assert_eq!(
            acquired.read("nested/deep-link.txt").unwrap(),
            b"real bytes"
        );
        assert_eq!(
            acquired.read("nested/dir-link/nested/inner.txt").unwrap(),
            b"inner"
        );
        // A link through another link resolves like the oracle's strict resolve.
        assert_eq!(acquired.read("chain.txt").unwrap(), b"real bytes");
        // Reacquisition is deterministic: materialized content, not link topology,
        // is the retained identity.
        let again = acquire(root.path(), &commit).expect("reacquire");
        assert_eq!(again.source_digest(), acquired.source_digest());

        let materialized = tempfile::tempdir().unwrap();
        acquired.materialize_into(materialized.path()).unwrap();
        let alias = materialized.path().join("alias.txt");
        assert_eq!(std::fs::read(&alias).unwrap(), b"real bytes");
        assert!(
            !std::fs::symlink_metadata(&alias)
                .unwrap()
                .file_type()
                .is_symlink(),
            "materialized output must contain no links"
        );
    }

    /// Oracle-derived refusals from `_materialize_task_tree`:
    /// absolute, escaping/broken, and cyclic links fail with Harbor's messages.
    #[cfg(unix)]
    #[test]
    fn pinned_tree_refuses_absolute_broken_escaping_and_cyclic_links() {
        let absolute =
            git_repo_with_task(&[("task.toml", b"m")], &[("alias.txt", "/etc/hostname")]);
        let error = acquire(absolute.0.path(), &absolute.1).expect_err("absolute link");
        assert!(
            matches!(&error, crate::model::wire::import::HarborImportError::InvalidPackage(message) if message.contains("Git task links must be relative")),
            "{error:?}"
        );

        let broken = git_repo_with_task(&[("task.toml", b"m")], &[("alias.txt", "missing.txt")]);
        let error = acquire(broken.0.path(), &broken.1).expect_err("broken link");
        assert!(
            matches!(&error, crate::model::wire::import::HarborImportError::InvalidPackage(message) if message.contains("Invalid Git task link")),
            "{error:?}"
        );

        // The target does not exist inside the staged task, so this escapes through
        // the oracle's strict-resolve failure exactly like a sparse checkout.
        let escaping =
            git_repo_with_task(&[("task.toml", b"m")], &[("alias.txt", "../outside.txt")]);
        let error = acquire(escaping.0.path(), &escaping.1).expect_err("escaping link");
        assert!(
            matches!(&error, crate::model::wire::import::HarborImportError::InvalidPackage(message) if message.contains("Invalid Git task link")),
            "{error:?}"
        );

        let cyclic = git_repo_with_task(&[("task.toml", b"m")], &[("loop", ".")]);
        let error = acquire(cyclic.0.path(), &cyclic.1).expect_err("cyclic directory link");
        assert!(
            matches!(&error, crate::model::wire::import::HarborImportError::InvalidPackage(message) if message.contains("Cyclic Git task directory")),
            "{error:?}"
        );
    }

    /// A task tree without links keeps its exact pre-change capture identity: the
    /// staging indirection must not alter paths, modes, or digests.
    #[cfg(unix)]
    #[test]
    fn pinned_tree_without_links_keeps_capture_identity() {
        let (root, commit) = git_repo_with_task(
            &[("task.toml", b"manifest"), ("data/real.txt", b"real bytes")],
            &[],
        );
        let acquired = acquire(root.path(), &commit).expect("plain tree");
        assert_eq!(acquired.read("data/real.txt").unwrap(), b"real bytes");
        assert_eq!(acquired.source_usage().1, 3);
    }
}
