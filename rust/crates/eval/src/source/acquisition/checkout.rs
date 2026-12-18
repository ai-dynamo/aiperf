// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Operator-host conversion into private disk custody; replay never executes helpers.

use crate::model::wire::import::HarborDatasetSourceLimits;
use crate::source::import::{AcquiredSource, HarborSource, acquire_source_tree};
use crate::source::{
    cache::CacheOptions, git_auth::ConversionConfig, pinned_dir::anchored_path,
    source_tree::open_private_directory,
};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Seek, Write},
    os::fd::AsRawFd,
    os::unix::{
        fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
        process::CommandExt,
    },
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};
use url::Url;

fn source_parts(source: &HarborSource) -> anyhow::Result<(&str, &str, &str)> {
    let HarborSource::PinnedGit {
        repository,
        revision,
        package_path,
    } = source
    else {
        anyhow::bail!("conversion requires a pinned Git task");
    };
    let root = if package_path == "task.toml" {
        ""
    } else {
        package_path
            .strip_suffix("/task.toml")
            .context("conversion requires a task manifest")?
    };
    Ok((repository, revision, root))
}

fn identity(source: &HarborSource, url: &str) -> anyhow::Result<String> {
    let (_, revision, root) = source_parts(source)?;
    Ok(format!(
        "{:x}",
        Sha256::digest(format!("{url}\0{}\0{root}", revision.to_ascii_lowercase()).as_bytes())
    ))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreparedReceipt {
    schema: String,
    source_identity: String,
    source_digest: ArtifactDigest,
    bytes: u64,
    entries: usize,
}

fn check_limits(source: &AcquiredSource, limits: HarborDatasetSourceLimits) -> anyhow::Result<()> {
    let (bytes, entries) = source.source_usage();
    anyhow::ensure!(
        bytes <= limits.bytes && entries <= limits.entries,
        "prepared source exceeds acquisition budget"
    );
    Ok(())
}

/// Reopen only captured bytes. No live configuration, filter, transport or credentials.
pub(crate) fn reopen(
    source: &HarborSource,
    url: &str,
    options: &CacheOptions,
    limits: HarborDatasetSourceLimits,
    expected: Option<&ArtifactDigest>,
) -> anyhow::Result<Option<AcquiredSource>> {
    let cache = crate::source::cache::open_root(&options.root)?;
    let id = identity(source, url)?;
    let path = anchored_path(&cache)?.join(format!("prepared-{id}"));
    let directory = match open_private_directory(&path) {
        Ok(directory) => directory,
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error.context("prepared source cache refused")),
    };
    let root = anchored_path(&directory)?;
    let mut candidates = Vec::new();
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name
            .to_str()
            .context("invalid prepared source cache entry")?;
        if name.starts_with(".prepared-") {
            continue;
        }
        anyhow::ensure!(
            name.len() == 64 && name.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "invalid prepared source cache entry"
        );
        if expected.is_none_or(|digest| digest.as_str().strip_prefix("blake3:") == Some(name)) {
            candidates.push(entry.path());
        }
    }
    if candidates.is_empty() {
        return Ok(None);
    }
    anyhow::ensure!(
        candidates.len() == 1,
        "offline source has multiple prepared representations; use an executable lock"
    );
    let prepared = open_private_directory(&candidates[0])?;
    let path = anchored_path(&prepared)?;
    anyhow::ensure!(
        fs::read_dir(&path)?.count() == 2,
        "unexpected prepared source cache entries"
    );
    let receipt: PreparedReceipt = serde_json::from_slice(&crate::source::read_bounded_lock(
        &path.join("receipt.json"),
        u64::MAX,
    )?)?;
    anyhow::ensure!(
        receipt.schema == "aiperf.eval.prepared-source/1"
            && receipt.source_identity == id
            && candidates[0].file_name().and_then(|name| name.to_str())
                == receipt.source_digest.as_str().strip_prefix("blake3:")
            && expected.is_none_or(|digest| *digest == receipt.source_digest),
        "prepared source receipt mismatch"
    );
    let tree = open_private_directory(&path.join("tree"))?;
    let acquired = acquire_source_tree(&anchored_path(&tree)?.join("."), "task.toml")?;
    anyhow::ensure!(
        acquired.source_digest() == receipt.source_digest
            && acquired.source_usage() == (receipt.bytes, receipt.entries),
        "prepared source content mismatch"
    );
    check_limits(&acquired, limits)?;
    Ok(Some(acquired))
}

pub(crate) fn retain(
    source: &HarborSource,
    url: &str,
    options: &CacheOptions,
    acquired: &AcquiredSource,
) -> anyhow::Result<()> {
    let cache = crate::source::cache::open_root(&options.root)?;
    let id = identity(source, url)?;
    let root = anchored_path(&cache)?.join(format!("prepared-{id}"));
    match fs::DirBuilder::new().mode(0o700).create(&root) {
        Ok(()) => (),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => (),
        Err(error) => return Err(error.into()),
    }
    let directory = open_private_directory(&root)?;
    let anchor = anchored_path(&directory)?;
    let staging = tempfile::Builder::new()
        .prefix(".prepared-")
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in(&anchor)?;
    let tree = staging.path().join("tree");
    fs::DirBuilder::new().mode(0o700).create(&tree)?;
    acquired.materialize_into(&tree)?;
    let (bytes, entries) = acquired.source_usage();
    let receipt = PreparedReceipt {
        schema: "aiperf.eval.prepared-source/1".into(),
        source_identity: id,
        source_digest: acquired.source_digest(),
        bytes,
        entries,
    };
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(staging.path().join("receipt.json"))?;
    file.write_all(&serde_json::to_vec(&receipt)?)?;
    file.sync_all()?;
    sync_tree(&tree)?;
    File::open(staging.path())?.sync_all()?;
    let digest = acquired.source_digest();
    let name = digest
        .as_str()
        .strip_prefix("blake3:")
        .context("invalid prepared source digest")?;
    let from = std::ffi::CString::new(
        staging
            .path()
            .file_name()
            .context("prepared staging name")?
            .as_encoded_bytes(),
    )?;
    let to = std::ffi::CString::new(name)?;
    match crate::source::pinned_dir::rename_noreplace_at(&directory, &from, &to) {
        Ok(()) => directory.sync_all()?,
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty
            ) =>
        {
            reopen(
                source,
                url,
                options,
                HarborDatasetSourceLimits {
                    bytes: u64::MAX,
                    entries: usize::MAX,
                },
                Some(&digest),
            )?
            .context("concurrent prepared source disappeared")?;
        }
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

fn sync_tree(root: &Path) -> anyhow::Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            sync_tree(&entry.path())?;
        } else {
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(entry.path())?
                .sync_all()?;
        }
    }
    File::open(root)?.sync_all()?;
    Ok(())
}

struct PrivateGit {
    _root: tempfile::TempDir,
    repository: PathBuf,
    worktree: PathBuf,
    home: PathBuf,
    source_url: String,
    deadline: Instant,
}
impl PrivateGit {
    fn command(&self, config: Option<&ConversionConfig>) -> Command {
        let mut command = crate::source::registry_git(&self.worktree);
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy();
            if name.starts_with("HARBOR_") || name.starts_with("AIPERF_HUB_") {
                command.env_remove(key);
            }
        }
        command
            .env("GIT_DIR", &self.repository)
            .env("GIT_COMMON_DIR", &self.repository)
            .env("GIT_WORK_TREE", &self.worktree)
            .env("GIT_INDEX_FILE", self.repository.join("index"))
            .env("GIT_ATTR_NOSYSTEM", "1")
            .env("HOME", &self.home)
            .env("XDG_CONFIG_HOME", &self.home)
            .args([
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "credential.helper=",
                "-c",
                "credential.interactive=false",
            ]);
        if let Some(config) = config {
            config.apply(&mut command);
        }
        command
    }
    fn run(
        &self,
        config: Option<&ConversionConfig>,
        args: &[&str],
        input: &[u8],
    ) -> anyhow::Result<File> {
        let mut command = self.command(config);
        command.args(args);
        run(&mut command, input, self.deadline)
    }
}

fn run(command: &mut Command, input: &[u8], deadline: Instant) -> anyhow::Result<File> {
    let (status, output) = run_status(command, input, deadline)?;
    anyhow::ensure!(
        status.success(),
        "source conversion command failed; helper diagnostics are withheld"
    );
    Ok(output)
}

fn run_status(
    command: &mut Command,
    input: &[u8],
    deadline: Instant,
) -> anyhow::Result<(std::process::ExitStatus, File)> {
    let mut stdin = tempfile::tempfile()?;
    stdin.write_all(input)?;
    stdin.rewind()?;
    let mut stdout = tempfile::tempfile()?;
    let stderr = tempfile::tempfile()?;
    command
        .process_group(0)
        .stdin(Stdio::from(stdin))
        .stdout(Stdio::from(stdout.try_clone()?))
        .stderr(Stdio::from(stderr.try_clone()?));
    let mut child = command
        .spawn()
        .map_err(|_| anyhow::anyhow!("cannot start source conversion command"))?;
    let status = observe_command(&mut child, &stderr, deadline);
    // SAFETY: the child owns a fresh process group, including filter descendants.
    unsafe {
        libc::kill(-(child.id() as i32), libc::SIGKILL);
    }
    let _ = child.wait();
    stdout.rewind()?;
    Ok((status?, stdout))
}

fn observe_command(
    child: &mut std::process::Child,
    stderr: &File,
    deadline: Instant,
) -> anyhow::Result<std::process::ExitStatus> {
    loop {
        anyhow::ensure!(
            stderr.metadata()?.len() <= crate::source::cache::diagnostic_limit(),
            "source conversion exceeded its diagnostic bound"
        );
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
            Ok(None) => anyhow::bail!("source conversion exceeded the acquisition deadline"),
            Err(_) => anyhow::bail!("cannot observe source conversion command"),
        }
    }
}

struct IndexRefresh {
    child: std::process::Child,
    input: Option<std::process::ChildStdin>,
    stderr: File,
    _stdout: File,
    write_failed: bool,
}

impl IndexRefresh {
    fn start(git: &PrivateGit, config: &ConversionConfig) -> anyhow::Result<Self> {
        let stdout = tempfile::tempfile()?;
        let stderr = tempfile::tempfile()?;
        let mut command = git.command(Some(config));
        command
            .args(["update-index", "-q", "--refresh", "--stdin"])
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::from(stdout.try_clone()?))
            .stderr(Stdio::from(stderr.try_clone()?));
        let child = command
            .spawn()
            .map_err(|_| anyhow::anyhow!("cannot start source index refresh"))?;
        let mut refresh = Self {
            child,
            input: None,
            stderr,
            _stdout: stdout,
            write_failed: false,
        };
        let input = refresh
            .child
            .stdin
            .take()
            .context("missing source index input")?;
        // SAFETY: input owns this live pipe descriptor; no other writer changes its flags.
        let flags = unsafe { libc::fcntl(input.as_raw_fd(), libc::F_GETFL) };
        anyhow::ensure!(flags >= 0, "cannot inspect source index input");
        // SAFETY: retain the existing descriptor flags and add nonblocking writes.
        anyhow::ensure!(
            unsafe { libc::fcntl(input.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) } >= 0,
            "cannot bound source index input writes"
        );
        refresh.input = Some(input);
        Ok(refresh)
    }

    fn push(&mut self, name: &str, deadline: Instant) -> anyhow::Result<()> {
        let mut record = name.as_bytes().to_vec();
        record.push(b'\n');
        let mut offset = 0;
        while offset < record.len() {
            anyhow::ensure!(
                Instant::now() < deadline,
                "source conversion exceeded the acquisition deadline"
            );
            anyhow::ensure!(
                self.stderr.metadata()?.len() <= crate::source::cache::diagnostic_limit(),
                "source conversion exceeded its diagnostic bound"
            );
            let Some(input) = &mut self.input else {
                break;
            };
            match input.write(&record[offset..]) {
                Ok(0) => {
                    self.write_failed = true;
                    self.input.take();
                    break;
                }
                Ok(count) => offset += count,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => (),
                Err(_) => {
                    self.write_failed = true;
                    self.input.take();
                    break;
                }
            }
        }
        Ok(())
    }

    fn finish(mut self, deadline: Instant) -> anyhow::Result<()> {
        self.input.take();
        let status = observe_command(&mut self.child, &self.stderr, deadline)?;
        anyhow::ensure!(
            status.code().is_some(),
            "source index refresh was interrupted"
        );
        if !status.success() || self.write_failed {
            tracing::warn!("LFS index refresh incomplete; actual source effects retained");
        }
        Ok(())
    }
}

impl Drop for IndexRefresh {
    fn drop(&mut self) {
        self.input.take();
        // SAFETY: this child owns its process group, including trusted clean descendants.
        unsafe {
            libc::kill(-(self.child.id() as i32), libc::SIGKILL);
        }
        let _ = self.child.wait();
    }
}

fn decoded_pointer(
    git: &PrivateGit,
    bytes: &[u8],
) -> anyhow::Result<Option<crate::source::lfs::Pointer>> {
    let mut command = git.command(None);
    // --check only decodes; ordinary pointer generation may execute clean extensions.
    command.args(["lfs", "pointer", "--check", "--stdin"]);
    let (status, _) = run_status(&mut command, bytes, git.deadline)?;
    match status.code() {
        Some(0) if bytes.is_empty() => Ok(None),
        Some(0) => crate::source::lfs::validated_transport_pointer(bytes).map(Some),
        Some(1) => Ok(None),
        _ => anyhow::bail!("cannot decode Git LFS pointer; helper diagnostics are withheld"),
    }
}

fn pinned_regular_path(root: &Path, relative: &Path) -> anyhow::Result<(File, PathBuf)> {
    let open_directory = |path: &Path| {
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
    };
    let mut directory = open_directory(root)?;
    for component in relative.parent().unwrap_or(Path::new("")).components() {
        let Component::Normal(name) = component else {
            anyhow::bail!("invalid private source path");
        };
        directory = open_directory(&anchored_path(&directory)?.join(name))?;
    }
    let name = relative
        .file_name()
        .context("missing private source filename")?;
    let path = anchored_path(&directory)?.join(name);
    Ok((directory, path))
}

fn copy_regular(from: &Path, to: &Path) -> anyhow::Result<()> {
    let mut input = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(from)?;
    let before = input.metadata()?;
    anyhow::ensure!(before.is_file(), "conversion input must be a regular file");
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut output = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(to)?;
    let copied = std::io::copy(
        &mut Read::by_ref(&mut input).take(before.len()),
        &mut output,
    )?;
    anyhow::ensure!(
        copied == before.len()
            && input.read(&mut [0; 1])? == 0
            && input.metadata()?.len() == before.len(),
        "conversion input changed size"
    );
    output.set_permissions(fs::Permissions::from_mode(
        before.permissions().mode() & 0o777,
    ))?;
    Ok(())
}

pub(crate) fn include_dependency(parent: &Path, value: &str) -> anyhow::Result<PathBuf> {
    let value = Path::new(value);
    anyhow::ensure!(
        !value.is_absolute(),
        "authored LFS includes cannot select host paths"
    );
    let mut path = parent.parent().unwrap_or(Path::new("")).to_owned();
    for part in value.components() {
        match part {
            Component::Normal(name) => path.push(name),
            Component::CurDir => (),
            Component::ParentDir => {
                anyhow::ensure!(path.pop(), "authored LFS include escapes the Git namespace");
            }
            _ => anyhow::bail!("invalid authored LFS include"),
        }
    }
    Ok(path)
}

fn include_applies(git: &PrivateGit, key: &str) -> anyhow::Result<bool> {
    let probe = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in(&git.home)?;
    let parent = probe.path().join("parent");
    let child = probe.path().join("child");
    fs::write(&child, b"[lfs]\n aiperfIncludeProbe = true\n")?;
    for (name, value) in [
        ("remote.origin.url", git.source_url.as_str()),
        (
            key,
            child.to_str().context("private config path is not UTF-8")?,
        ),
    ] {
        let mut command = git.command(None);
        command
            .args(["config", "--file"])
            .arg(&parent)
            .arg(name)
            .arg(value);
        run(&mut command, &[], git.deadline)?;
    }
    let mut command = git.command(None);
    command
        .args(["-c", "core.bare=false", "config", "--file"])
        .arg(&parent)
        .args(["--includes", "--null", "--list"]);
    let mut output = String::new();
    run(&mut command, &[], git.deadline)?.read_to_string(&mut output)?;
    Ok(output
        .split('\0')
        .any(|record| record == "lfs.aiperfincludeprobe\ntrue"))
}

fn allowed_lfs_key(key: &str) -> bool {
    matches!(
        key,
        "lfs.url"
            | "lfs.fetchinclude"
            | "lfs.fetchexclude"
            | "lfs.skipdownloaderrors"
            | "remote.origin.lfsurl"
    )
}

/// Includes are resolved as pinned Git data, never as host configuration files.
fn lfs_values(
    git: &PrivateGit,
    revision: &str,
    path: &Path,
    active: &mut BTreeSet<PathBuf>,
    values: &mut Vec<(String, OsString)>,
) -> anyhow::Result<()> {
    let name = path
        .to_str()
        .context("LFS configuration path is not UTF-8")?;
    let mut listing = String::new();
    git.run(
        None,
        &["--literal-pathspecs", "ls-tree", "-z", revision, "--", name],
        &[],
    )?
    .read_to_string(&mut listing)?;
    if listing.is_empty() {
        return Ok(());
    }
    anyhow::ensure!(
        listing.starts_with("100644 blob ") || listing.starts_with("100755 blob "),
        "LFS includes must name regular pinned Git files"
    );
    anyhow::ensure!(
        active.insert(path.to_owned()),
        "cyclic authored LFS configuration"
    );
    let object = format!("{revision}:{name}");
    let mut reader = BufReader::new(git.run(
        None,
        &[
            "config",
            "--no-includes",
            "--blob",
            &object,
            "--null",
            "--list",
        ],
        &[],
    )?);
    let mut record = Vec::new();
    while reader.read_until(0, &mut record)? != 0 {
        anyhow::ensure!(
            record.pop() == Some(0),
            "incomplete LFS configuration record"
        );
        let (key, value): (&[u8], &[u8]) = record
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or((record.as_slice(), b"true".as_slice()), |at| {
                (&record[..at], &record[at + 1..])
            });
        let original_key = std::str::from_utf8(key)?;
        let key = original_key.to_ascii_lowercase();
        let value = std::str::from_utf8(value)?;
        if key == "include.path"
            || key.starts_with("includeif.")
                && key.ends_with(".path")
                && include_applies(git, original_key)?
        {
            lfs_values(
                git,
                revision,
                &include_dependency(path, value)?,
                active,
                values,
            )?;
        } else if allowed_lfs_key(&key)
            || original_key.starts_with("lfs.extension.") && original_key.ends_with(".priority")
        {
            // Extension names are case-sensitive. Authored commands are never admitted.
            values.push((original_key.to_owned(), value.into()));
        }
        record.clear();
    }
    active.remove(path);
    Ok(())
}

/// Delegate include/exclude matching to Git LFS without scanning unrelated source blobs.
/// This generated tree is only a path oracle, never source identity or payload authority.
fn lfs_selected_paths(
    git: &PrivateGit,
    values: &[(String, OsString)],
    names: &[(String, &Path)],
) -> anyhow::Result<BTreeSet<String>> {
    let value = |key: &str| {
        values
            .iter()
            .rev()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.to_str().context("LFS path selection is not UTF-8"))
            .transpose()
    };
    let include = value("lfs.fetchinclude")?.unwrap_or("");
    let exclude = value("lfs.fetchexclude")?.unwrap_or("");
    if include.is_empty() && exclude.is_empty() {
        return Ok(names.iter().map(|(name, _)| name.clone()).collect());
    }
    let mut oid = String::new();
    git.run(
        None,
        &["hash-object", "-w", "--stdin"],
        b"version https://git-lfs.github.com/spec/v1\noid sha256:0000000000000000000000000000000000000000000000000000000000000000\nsize 1\n",
    )?.read_to_string(&mut oid)?;
    let index = git.repository.join("selection-index");
    let mut command = git.command(None);
    command
        .env("GIT_INDEX_FILE", &index)
        .args(["read-tree", "--empty"]);
    run(&mut command, &[], git.deadline)?;
    let mut entries = Vec::new();
    for (name, _) in names {
        write!(&mut entries, "100644 {}\t{name}\0", oid.trim())?;
    }
    let mut command = git.command(None);
    command
        .env("GIT_INDEX_FILE", &index)
        .args(["update-index", "--add", "-z", "--index-info"]);
    run(&mut command, &entries, git.deadline)?;
    let mut command = git.command(None);
    command.env("GIT_INDEX_FILE", &index).arg("write-tree");
    let mut tree = String::new();
    run(&mut command, &[], git.deadline)?.read_to_string(&mut tree)?;
    #[derive(Deserialize)]
    struct Selection {
        files: Option<Vec<SelectedFile>>,
    }
    #[derive(Deserialize)]
    struct SelectedFile {
        name: String,
    }
    let output = git.run(
        None,
        &[
            "lfs",
            "ls-files",
            "--json",
            &format!("--include={include}"),
            &format!("--exclude={exclude}"),
            tree.trim(),
        ],
        &[],
    )?;
    let selection: Selection = serde_json::from_reader(output)?;
    let requested = names
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<BTreeSet<_>>();
    let mut selected = BTreeSet::new();
    for file in selection.files.unwrap_or_default() {
        anyhow::ensure!(
            requested.contains(file.name.as_str()),
            "unexpected LFS selection path"
        );
        selected.insert(file.name);
    }
    Ok(selected)
}

fn retain_attributes(git: &PrivateGit, config: &mut ConversionConfig) -> anyhow::Result<()> {
    let mut attributes = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(git._root.path().join("attributes"))?;
    for path in &config.attribute_files {
        // These paths are operator-owned configuration, not authored task paths.
        // Follow an operator's dotfile link, then retain only its opened regular file.
        let mut input = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => anyhow::bail!("cannot retain operator attribute source"),
        };
        anyhow::ensure!(
            input.metadata()?.is_file(),
            "operator attributes must be regular files"
        );
        let length = input.metadata()?.len();
        let count = std::io::copy(&mut Read::by_ref(&mut input).take(length), &mut attributes)?;
        anyhow::ensure!(
            count == length && input.read(&mut [0; 1])? == 0 && input.metadata()?.len() == length,
            "operator attributes changed during capture"
        );
        attributes.write_all(b"\n")?;
    }
    config.values.push((
        "core.attributesFile".into(),
        git._root.path().join("attributes").into_os_string(),
    ));
    Ok(())
}

fn lfs_attribute_paths(
    git: &PrivateGit,
    config: &ConversionConfig,
    prefix: &str,
    files: &[&Path],
) -> anyhow::Result<BTreeSet<String>> {
    let mut input = Vec::new();
    let mut requested = BTreeSet::new();
    for relative in files {
        let name = format!(
            "{prefix}{}",
            relative.to_str().context("source path is not UTF-8")?
        );
        input.extend_from_slice(name.as_bytes());
        input.push(0);
        requested.insert(name);
    }
    let mut attrs = BufReader::new(git.run(
        Some(config),
        &[
            "-c",
            "core.bare=false",
            "check-attr",
            "--cached",
            "-z",
            "--stdin",
            "filter",
        ],
        &input,
    )?);
    let mut filtered = BTreeSet::new();
    loop {
        let mut name = Vec::new();
        if attrs.read_until(0, &mut name)? == 0 {
            break;
        }
        let mut attribute = Vec::new();
        let mut value = Vec::new();
        anyhow::ensure!(
            name.pop() == Some(0)
                && attrs.read_until(0, &mut attribute)? > 0
                && attribute.pop() == Some(0)
                && attrs.read_until(0, &mut value)? > 0
                && value.pop() == Some(0),
            "incomplete index attribute record"
        );
        let name = std::str::from_utf8(&name)?;
        anyhow::ensure!(requested.contains(name), "unexpected attribute path");
        if value == b"lfs" {
            filtered.insert(name.to_owned());
        }
    }
    Ok(filtered)
}

pub(crate) fn prepare(
    source: &HarborSource,
    url: &str,
    options: &CacheOptions,
    raw: &Path,
    files: &[&Path],
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !options.offline,
        "offline conversion requires a retained prepared source"
    );
    let (repository, revision, task_root) = source_parts(source)?;
    let mut config = ConversionConfig::capture(url, crate::source::cache::operation_deadline())?;
    let directory = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir()?;
    let worktree = directory.path().join("worktree");
    let home = directory.path().join("home");
    fs::DirBuilder::new().mode(0o700).create(&worktree)?;
    fs::DirBuilder::new().mode(0o700).create(&home)?;
    let git = PrivateGit {
        repository: directory.path().join("repository"),
        worktree,
        home,
        source_url: url.to_owned(),
        deadline: crate::source::cache::operation_deadline(),
        _root: directory,
    };
    let format = if revision.len() == 64 {
        "sha256"
    } else {
        "sha1"
    };
    let mut initialize = crate::source::registry_git(&git.worktree);
    initialize
        .env("GIT_DIR", &git.repository)
        .env("GIT_COMMON_DIR", &git.repository)
        .env("HOME", &git.home)
        .env("XDG_CONFIG_HOME", &git.home)
        .args([
            "init",
            "--bare",
            "--template=",
            &format!("--object-format={format}"),
        ])
        .arg(&git.repository);
    run(&mut initialize, &[], git.deadline)?;
    git.run(None, &["config", "core.bare", "false"], &[])?;
    let mut find = crate::source::registry_git(Path::new(repository));
    find.args(["rev-parse", "--git-path", "objects"]);
    let mut objects = String::new();
    run(&mut find, &[], git.deadline)?.read_to_string(&mut objects)?;
    let original_objects = Path::new(repository).join(objects.trim());
    fs::write(
        git.repository.join("objects/info/alternates"),
        format!(
            "{}\n",
            original_objects
                .canonicalize()?
                .to_str()
                .context("Git object directory is not UTF-8")?
        ),
    )?;
    git.run(None, &["-c", "core.bare=false", "read-tree", revision], &[])?;
    fs::write(git.repository.join("HEAD"), format!("{revision}\n"))?;
    git.run(None, &["config", "remote.origin.url", url], &[])?;
    let mut metadata = BufReader::new(git.run(
        None,
        &["-c", "core.bare=false", "ls-files", "--stage", "-z"],
        &[],
    )?);
    let mut modes = BTreeMap::new();
    let mut blob_ids = BTreeMap::new();
    let mut record = Vec::new();
    while metadata.read_until(0, &mut record)? != 0 {
        anyhow::ensure!(record.pop() == Some(0), "incomplete index entry");
        let at = record
            .iter()
            .position(|byte| *byte == b'\t')
            .context("invalid index entry")?;
        let mut header = std::str::from_utf8(&record[..at])?.split_whitespace();
        let mode = header.next().context("missing index mode")?.to_owned();
        let oid = header.next().context("missing index object")?.to_owned();
        let name = std::str::from_utf8(&record[at + 1..])?.to_owned();
        blob_ids.insert(name.clone(), oid);
        modes.insert(name, mode);
        record.clear();
    }
    retain_attributes(&git, &mut config)?;
    let prefix = if task_root.is_empty() {
        String::new()
    } else {
        format!("{task_root}/")
    };
    let has_explicit_pull = task_root.is_empty()
        && crate::source::lfs::uses_lfs(Path::new(repository), revision, false)?;
    let has_root_checkout = has_explicit_pull && config.has_lfs_clean();
    let lfs_attributes = if config.known_lfs() || has_explicit_pull {
        lfs_attribute_paths(&git, &config, &prefix, files)?
    } else {
        BTreeSet::new()
    };
    let lfs_active = !lfs_attributes.is_empty() || has_explicit_pull;
    let mut values = Vec::new();
    if lfs_active
        && modes
            .get(".lfsconfig")
            .is_some_and(|mode| mode == "100644" || mode == "100755")
    {
        lfs_values(
            &git,
            revision,
            Path::new(".lfsconfig"),
            &mut BTreeSet::new(),
            &mut values,
        )?;
    }
    if lfs_active {
        values.extend(
            config
                .values
                .iter()
                .filter(|(key, _)| allowed_lfs_key(&key.to_ascii_lowercase()))
                .map(|(key, value)| (key.to_ascii_lowercase(), value.clone())),
        );
    }
    let route = values
        .iter()
        .rev()
        .find(|(key, _)| key == "lfs.url")
        .or_else(|| {
            values
                .iter()
                .rev()
                .find(|(key, _)| key == "remote.origin.lfsurl")
        })
        .map(|(_, value)| {
            value
                .to_str()
                .context("LFS endpoint is not UTF-8")
                .and_then(|value| Url::parse(value).map_err(Into::into))
        })
        .transpose()?;
    if let Some(route) = &route {
        crate::source::lfs::admit_endpoint(route)?;
    }
    config.values.retain(|(key, _)| {
        !key.to_ascii_lowercase().starts_with("lfs.") || key.starts_with("lfs.extension.")
    });
    let mut control = File::create(git.worktree.join(".lfsconfig"))?;
    control.set_permissions(fs::Permissions::from_mode(0o600))?;
    for (key, value) in &values {
        // Git writes only our selected inert facts; authored includes never reach this file.
        let mut command = git.command(None);
        command
            .args(["config", "--no-includes", "--file"])
            .arg(git.worktree.join(".lfsconfig"))
            .arg(key)
            .arg(value);
        run(&mut command, &[], git.deadline)?;
    }
    control.flush()?;
    let mut names = Vec::new();
    for relative in files {
        let path = relative.to_str().context("source path is not UTF-8")?;
        let name = format!("{prefix}{path}");
        anyhow::ensure!(
            matches!(
                modes.get(&name).map(String::as_str),
                Some("100644" | "100755")
            ),
            "source/index regular-file mismatch"
        );
        // Retain real regular siblings for operator filters. Never create authored links.
        if name != ".lfsconfig" {
            copy_regular(&raw.join(relative), &git.worktree.join(&name))?;
        }
        names.push((name, *relative));
    }
    let lfs_selection = if lfs_active {
        lfs_selected_paths(&git, &values, &names)?
    } else {
        BTreeSet::new()
    };
    let mut authored_pointers = BTreeMap::new();
    let mut available = BTreeSet::new();
    if config.known_lfs() || has_explicit_pull {
        let seed = tempfile::tempdir()?;
        let mut pointers = BTreeMap::<String, (crate::source::lfs::Pointer, &Path)>::new();
        for (name, path) in &names {
            if !lfs_attributes.contains(name) || !lfs_selection.contains(name) {
                continue;
            }
            let file = raw.join(path);
            if fs::symlink_metadata(&file)?.len() < 1024
                && let Some(pointer) =
                    decoded_pointer(&git, &crate::source::read_bounded_lock(&file, 1024)?)?
            {
                if let Some((existing, _)) = pointers.get(&pointer.oid) {
                    anyhow::ensure!(
                        existing.size == pointer.size,
                        "conflicting Git LFS pointer sizes"
                    );
                } else {
                    let target = seed.path().join(path);
                    fs::create_dir_all(target.parent().context("transport seed parent")?)?;
                    fs::write(&target, pointer.transport_bytes())?;
                    pointers.insert(pointer.oid.clone(), (pointer.clone(), *path));
                }
                authored_pointers.insert(name.clone(), pointer);
            }
        }
        let paths = pointers.values().map(|(_, path)| *path).collect::<Vec<_>>();
        let skip_errors = values
            .iter()
            .rev()
            .find(|(key, _)| key == "lfs.skipdownloaderrors")
            .is_some_and(|(_, value)| {
                matches!(
                    value.to_string_lossy().to_ascii_lowercase().as_str(),
                    "true" | "yes" | "on" | "1"
                )
            })
            || config.lfs_environment.iter().any(|(key, value)| {
                key == "GIT_LFS_SKIP_DOWNLOAD_ERRORS"
                    && !matches!(
                        value.to_string_lossy().to_ascii_lowercase().as_str(),
                        "" | "false" | "no" | "off" | "0"
                    )
            });
        let optional_download = !config.known_lfs() || !config.lfs_required()? || skip_errors;
        let hydrated = crate::source::lfs::hydrate(
            seed.path(),
            &paths,
            url,
            revision,
            options,
            route.as_ref(),
        );
        match hydrated {
            Ok(()) => {
                for (oid, (_, path)) in pointers {
                    let target = git
                        .repository
                        .join("lfs/objects")
                        .join(&oid[..2])
                        .join(&oid[2..4])
                        .join(&oid);
                    copy_regular(&seed.path().join(path), &target)?;
                    available.insert(oid);
                }
            }
            Err(error) if crate::source::lfs::unavailable(&error) && optional_download => {
                config.disable_lfs();
                tracing::warn!("LFS download incomplete; pointer bytes retained");
            }
            Err(error) => return Err(error),
        }
    }
    let input = names
        .iter()
        .flat_map(|(name, _)| name.as_bytes().iter().copied().chain(std::iter::once(0)))
        .collect::<Vec<_>>();
    let mut command = git.command(Some(&config));
    command.env("GIT_ATTR_SOURCE", revision).args([
        "-c",
        "core.bare=false",
        "checkout-index",
        "--temp",
        "-z",
        "--stdin",
    ]);
    let mut outputs = BufReader::new(run(&mut command, &input, git.deadline)?);
    let mut seen = BTreeSet::new();
    while outputs.read_until(0, &mut record)? != 0 {
        anyhow::ensure!(
            record.pop() == Some(0),
            "incomplete converted output record"
        );
        let at = record
            .iter()
            .position(|byte| *byte == b'\t')
            .context("invalid converted output record")?;
        let temporary = std::str::from_utf8(&record[..at])?;
        anyhow::ensure!(
            Path::new(temporary).components().count() == 1 && temporary.starts_with(".merge_file_"),
            "invalid converted temporary path"
        );
        let name = std::str::from_utf8(&record[at + 1..])?;
        let (_, relative) = names
            .iter()
            .find(|(original, _)| original == name)
            .context("unrequested converted path")?;
        anyhow::ensure!(seen.insert(name.to_owned()), "duplicate converted output");
        copy_regular(&git.worktree.join(temporary), &raw.join(relative))?;
        fs::set_permissions(
            raw.join(relative),
            fs::Permissions::from_mode(if modes[name] == "100755" {
                0o755
            } else {
                0o644
            }),
        )?;
        record.clear();
    }
    anyhow::ensure!(seen.len() == names.len(), "converted source is incomplete");
    // Pull can fetch without clean; only its checkout phase is then a no-op.
    if has_root_checkout {
        // Root checkout observes completed regular conversions, never authored links.
        for (name, relative) in &names {
            if name != ".lfsconfig" {
                let (_directory, to) = pinned_regular_path(&git.worktree, Path::new(name))?;
                copy_regular(&raw.join(relative), &to)?;
            }
        }
        let index = git.repository.join("cached-checkout-index");
        let mut command = git.command(None);
        command
            .env("GIT_INDEX_FILE", &index)
            .args(["read-tree", "--empty"]);
        run(&mut command, &[], git.deadline)?;
        let mut entries = Vec::new();
        for name in authored_pointers.keys() {
            write!(
                &mut entries,
                "{} {} 2\t{name}\0",
                modes[name], blob_ids[name]
            )?;
        }
        let mut command = git.command(None);
        command
            .env("GIT_INDEX_FILE", &index)
            .args(["update-index", "--add", "-z", "--index-info"]);
        run(&mut command, &entries, git.deadline)?;
        let mut refresh: Option<IndexRefresh> = None;
        for (name, _) in &names {
            let Some(original) = authored_pointers.get(name) else {
                continue;
            };
            if !available.contains(&original.oid) {
                continue;
            }
            let (_directory, path) = pinned_regular_path(&git.worktree, Path::new(name))?;
            if fs::symlink_metadata(&path)?.len() >= 1024 {
                continue;
            }
            let current = decoded_pointer(&git, &crate::source::read_bounded_lock(&path, 1024)?)?;
            if current.is_none_or(|pointer| pointer.oid != original.oid) {
                // Actual pull leaves materialized content and different-OID pointers alone.
                continue;
            }
            let before_file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
                .open(&path)?;
            let before = before_file.metadata()?;
            anyhow::ensure!(before.is_file(), "invalid LFS checkout input");
            let mut command = git.command(Some(&config));
            // This exact-path checkout invokes SmudgeToFile(download=false). A private
            // stage-2 entry avoids checkout's glob arguments without changing provenance.
            command
                .env("GIT_INDEX_FILE", &index)
                .args(["lfs", "checkout", "--to"])
                .arg(&path)
                .args(["--ours", "--", name]);
            let (status, _) = run_status(&mut command, &[], git.deadline)?;
            let after = fs::symlink_metadata(&path)?;
            anyhow::ensure!(after.is_file(), "invalid LFS checkout output");
            if (after.dev(), after.ino()) == (before.dev(), before.ino()) {
                // The retained before-image prevents inode reuse. An actual no-op leaves
                // the original pointer in place, never an empty temporary stand-in.
                anyhow::ensure!(
                    status.success(),
                    "LFS checkout failed before producing output"
                );
                continue;
            }
            anyhow::ensure!(
                status.success() || status.code() == Some(2),
                "LFS cached checkout failed outside ordinary conversion"
            );
            if !status.success() {
                // RunToPath reports an ordinary smudge failure as exit 2 after creating
                // output. Root pull logs this and retains those actual (possibly empty)
                // bytes. Startup, deadline and diagnostic failures already returned above.
                tracing::warn!("LFS root checkout incomplete; actual helper output retained");
            }
            if status.success() {
                if refresh.is_none() {
                    refresh = Some(IndexRefresh::start(&git, &config)?);
                }
                if let Some(refresh) = &mut refresh {
                    refresh.push(name, git.deadline)?;
                }
            }
        }
        if let Some(refresh) = refresh {
            refresh.finish(git.deadline)?;
        }
        // Clean runs against the original retained index and real worktree bytes.
        // Capture its regular sibling effects only after the owned refresh joins.
        for (name, relative) in &names {
            if name != ".lfsconfig" {
                let (_directory, from) = pinned_regular_path(&git.worktree, Path::new(name))?;
                copy_regular(&from, &raw.join(relative))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helper_mutations_cannot_route_regular_capture_through_parent_links() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        fs::write(outside.path().join("canary"), b"outside bytes").unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join("parent")).unwrap();
        assert!(pinned_regular_path(root.path(), Path::new("parent/canary")).is_err());
        assert!(pinned_regular_path(root.path(), Path::new("../canary")).is_err());
        fs::write(root.path().join("regular"), b"inside bytes").unwrap();
        let (_directory, path) = pinned_regular_path(root.path(), Path::new("regular")).unwrap();
        assert_eq!(fs::read(path).unwrap(), b"inside bytes");
    }
}
