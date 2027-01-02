// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Eval source acquisition, cache custody and atomic source/lock publication.

pub mod cache;
#[cfg(unix)]
pub(crate) mod checkout;
#[cfg(unix)]
pub(crate) mod git_auth;

/// Explicit view of source-owned credential mechanisms for OS integration proof.
#[cfg(all(unix, any(test, feature = "test-util")))]
#[doc(hidden)]
pub mod integration_support {
    pub use crate::source::git_auth::{
        ConversionConfig, GitFetch, OperatorConfig, PreparedTransport, PrivateCredentials,
        apply_config, approve_private, credential_fields, isolated_git, private_output,
    };
}
#[cfg(unix)]
pub mod hub_cache;
#[cfg(all(test, unix))]
pub(crate) use aiperf_test_support::isolation;
#[cfg(unix)]
pub mod lfs;
#[cfg(unix)]
pub(crate) mod pinned_dir;
#[cfg(unix)]
pub mod selected;
#[cfg(unix)]
pub mod source_tree;

/// Progress sink for dataset source acquisition.
pub trait AcquisitionProgress: Send + Sync {
    /// One member's source settled (package cache hit/download or Git checkout),
    /// `completed` of `total` selected package and Git members.
    fn progressed(&self, completed: usize, total: usize);
}

use crate::source::import::ImportedTask;

use crate::model::wire::import::{HarborDatasetLockV1, HarborDatasetMetadataLockV1};
use crate::source::import::HarborGitCredentials;
use anyhow::Context as _;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io::{self, Read},
    path::Path,
    process::{Command, Output, Stdio},
    thread,
    time::{Duration, Instant},
};

/// What one resolution did about the selected sources.
///
/// Resolution must not acquire merely to choose a route, and a binding stage
/// must not acquire a second time what resolution already holds. The states are
/// therefore distinct inputs to binding, not a flag beside an optional bag of
/// unrelated tasks: a `LockOnly` resolution obliges the binding stage to
/// acquire, and an acquired state obliges it to consume what is here.
///
/// Both acquired states carry contract-owned imports only. The configured
/// selection is applied by the binding stage, so the retained state is
/// **acquired but unbound**: no task-binding runtime type, no prepared resource
/// and no lease over a mutable checkout is held here.
#[derive(Debug)]
pub enum ResolvedSources {
    /// Resolution read and validated the lock only; binding must acquire.
    LockOnly,
    /// A V1 lock: the complete release was acquired and every member imported,
    /// in lock order. The configured selection is applied later without
    /// renumbering the retained ordinals.
    V1 { imported: Vec<ImportedTask> },
    /// A V2 lock: exactly the immutable acquired selection, in receipt order.
    V2 {
        imported: Vec<ImportedTask>,
        files: BTreeMap<String, Vec<u8>>,
    },
}
#[cfg(unix)]
use std::{
    ffi::CString,
    fs::{File, OpenOptions},
    io::Write,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt},
        },
    },
};
const EXECUTABLE_LOCK_KIND: &str = "harbor-dataset-lock-v1";
const METADATA_LOCK_KIND: &str = "harbor-dataset-metadata-lock-v1";

/// A strictly decoded metadata or executable dataset lock.
pub enum LockDocument {
    /// `harbor-dataset-metadata-lock-v1`: release metadata only.
    Metadata(HarborDatasetMetadataLockV1),
    /// `harbor-dataset-lock-v1`: metadata plus every member's content digests.
    Executable(HarborDatasetLockV1),
    /// `harbor-dataset-lock-v2`: immutable membership and its acquired selection.
    Selected(crate::model::wire::dataset::DatasetLockV2),
}

impl LockDocument {
    /// The V1 Git metadata, without projecting source-neutral V2 identities into V1.
    #[cfg(unix)]
    pub fn metadata(&self) -> anyhow::Result<&HarborDatasetMetadataLockV1> {
        match self {
            Self::Metadata(metadata) => Ok(metadata),
            Self::Executable(lock) => Ok(lock.metadata()),
            Self::Selected(_) => anyhow::bail!("V2 locks use selected-source acquisition"),
        }
    }
}

/// Reads a lock (bounded, no-follow) and decodes it strictly by its schema
/// tag. Returns the decoded lock and the file's exact bytes.
pub fn read_lock_document(path: &Path) -> anyhow::Result<(LockDocument, Vec<u8>)> {
    #[derive(serde::Deserialize)]
    struct SchemaTag {
        schema: String,
    }
    let bytes = read_bounded_lock(path, u64::MAX)?;
    // The read above names the path on every I/O refusal, and the unknown-tag
    // arm below names the tag it rejected. The decode between them used to
    // drop both, so an operator holding several locks could not tell which
    // document was broken or why: a truncated download and a wrong-shape
    // document produced the same sentence.
    let tag: SchemaTag = serde_json::from_slice(&bytes).map_err(|error| {
        anyhow::anyhow!("{}: invalid dataset lock JSON: {error}", path.display())
    })?;
    let document = match tag.schema.as_str() {
        EXECUTABLE_LOCK_KIND => LockDocument::Executable(
            HarborDatasetLockV1::from_json_bytes(&bytes)
                .with_context(|| format!("reading dataset lock {}", path.display()))?,
        ),
        "harbor-dataset-lock-v2" => LockDocument::Selected(
            crate::model::wire::dataset::DatasetLockV2::from_json_bytes(&bytes)
                .with_context(|| format!("reading dataset lock {}", path.display()))?,
        ),
        METADATA_LOCK_KIND => LockDocument::Metadata(
            HarborDatasetMetadataLockV1::from_json_bytes(&bytes)
                .with_context(|| format!("reading dataset lock {}", path.display()))?,
        ),
        // Name the tag that was found: a lock written by a newer aiperf is the
        // usual cause, and "unknown dataset lock schema" alone leaves the
        // operator with no way to tell which document was rejected.
        _ => anyhow::bail!(
            "{}: unknown dataset lock schema {:?}",
            path.display(),
            tag.schema
        ),
    };
    Ok((document, bytes))
}

const MAX_GIT_COMMAND_OUTPUT_BYTES: usize = 1024 * 1024;
const GIT_MATERIALIZATION_TIMEOUT: Duration = Duration::from_secs(60);

/// Runs a Git command with bounded output and the source-operation deadline.
pub fn git_output_bounded(command: &mut Command) -> anyhow::Result<Output> {
    git_output_with_limit(command, MAX_GIT_COMMAND_OUTPUT_BYTES)
}

/// Runs a Git command with an explicit stdout bound and bounded stderr.
pub fn git_output_with_limit(command: &mut Command, stdout_limit: usize) -> anyhow::Result<Output> {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn()?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow::anyhow!("could not capture Git command stdout"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| anyhow::anyhow!("could not capture Git command stderr"))?;
    let stdout = match thread::Builder::new()
        .name("aiperf-git-stdout".to_owned())
        .spawn(move || read_git_output(stdout, stdout_limit))
    {
        Ok(reader) => reader,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error).context("start Git stdout reader");
        }
    };
    let stderr = match thread::Builder::new()
        .name("aiperf-git-stderr".to_owned())
        .spawn(move || read_git_output(stderr, MAX_GIT_COMMAND_OUTPUT_BYTES))
    {
        Ok(reader) => reader,
        Err(error) => {
            // The killed child closes stdout, so its reader ends.
            let _ = child.kill();
            let _ = child.wait();
            let _ = stdout.join();
            return Err(error).context("start Git stderr reader");
        }
    };
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if started.elapsed() >= GIT_MATERIALIZATION_TIMEOUT {
            let _ = child.kill();
            let _ = child.wait();
            let _ = stdout.join();
            let _ = stderr.join();
            anyhow::bail!("pinned Git materialization exceeded its time limit");
        }
        thread::sleep(Duration::from_millis(10));
    };
    let stdout = stdout
        .join()
        .map_err(|_| anyhow::anyhow!("Git stdout reader panicked"))??;
    let stderr = stderr
        .join()
        .map_err(|_| anyhow::anyhow!("Git stderr reader panicked"))??;
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

fn read_git_output(mut source: impl Read, limit: usize) -> io::Result<Vec<u8>> {
    let mut output = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        let count = source.read(&mut buffer)?;
        if count == 0 {
            return Ok(output);
        }
        if output.len().saturating_add(count) > limit {
            return Err(io::Error::other("Git command output exceeded its limit"));
        }
        output.extend_from_slice(&buffer[..count]);
    }
}

/// Locked task-repository URL mappings plus any fetched object repositories,
/// retained for the acquisition's lifetime. Shared with `eval run`'s
/// `dataset.kind: harbor`, which re-acquires a lock exactly as `acquire`
/// does.
#[derive(Debug)]
pub struct Repositories {
    /// Exact source URL to retained or caller-supplied repository mapping.
    pub mappings: HashMap<String, String>,
    /// Per-URL source-cache accounting; never substitutes for lock re-verification.
    pub receipts: Vec<cache::SourceCacheReceipt>,
    _retained: Vec<tempfile::TempDir>,
}

/// Maps locked URLs to explicit `URL=PATH` repositories or, with `allow_fetch`,
/// private repositories copied from the persistent cache. Missing objects are
/// fetched over HTTPS at the locked commits; warm cache hits perform no fetch.
pub fn acquire_repositories(
    metadata: &HarborDatasetMetadataLockV1,
    values: &[String],
    allow_fetch: bool,
) -> anyhow::Result<Repositories> {
    if let Some(repositories) = fully_mapped(metadata, values)? {
        return Ok(repositories);
    }
    if !allow_fetch {
        anyhow::bail!(
            "every locked URL requires --repository or explicit --fetch (also for --offline cache reads)"
        );
    }
    acquire_repositories_with_options(
        metadata,
        values,
        allow_fetch,
        &cache::CacheOptions::from_env()?,
        None,
    )
}

/// Returns explicit mappings only when every locked source is supplied.
pub fn fully_mapped(
    metadata: &HarborDatasetMetadataLockV1,
    values: &[String],
) -> anyhow::Result<Option<Repositories>> {
    let mappings = mappings(values, metadata)?;
    Ok(metadata
        .members()
        .iter()
        .all(|member| mappings.contains_key(member.git_url()))
        .then_some(Repositories {
            mappings,
            receipts: Vec::new(),
            _retained: Vec::new(),
        }))
}

/// Explicit cache/offline policy for the one-command preparation pipeline.
/// The returned private repositories still require executable-lock `reacquire`.
pub fn acquire_repositories_with_options(
    metadata: &HarborDatasetMetadataLockV1,
    values: &[String],
    allow_fetch: bool,
    options: &cache::CacheOptions,
    credentials: Option<&HarborGitCredentials>,
) -> anyhow::Result<Repositories> {
    let mut mappings = mappings(values, metadata)?;
    let mut urls = BTreeMap::<&str, BTreeMap<&str, std::collections::BTreeSet<&str>>>::new();
    for member in metadata.members() {
        urls.entry(member.git_url())
            .or_default()
            .entry(member.git_commit_id())
            .or_default()
            .insert(member.path());
    }
    let mut retained = Vec::new();
    let mut receipts = Vec::new();
    for (url, members) in urls {
        if mappings.contains_key(url) {
            continue;
        }
        if !allow_fetch {
            anyhow::bail!(
                "every locked URL requires --repository or explicit --fetch (also for --offline cache reads)"
            );
        }
        let (directory, receipt) = cache::acquire(
            url,
            &members,
            options,
            credentials.and_then(|credentials| credentials.transport(url)),
        )?;
        receipts.push(receipt);
        mappings.insert(
            url.to_owned(),
            directory
                .path()
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("task object repository path must be UTF-8"))?
                .to_owned(),
        );
        retained.push(directory);
    }
    Ok(Repositories {
        mappings,
        receipts,
        _retained: retained,
    })
}

/// Refuses invalid explicit budgets before reading or retaining any source.
pub fn validate_limits(bytes: u64, entries: usize) -> anyhow::Result<()> {
    if bytes == 0 || entries == 0 {
        anyhow::bail!("source limits must be positive");
    }
    Ok(())
}

/// Parses the repeated exact `URL=PATH` mappings: every URL must be a
/// locked one, name an existing directory, and appear once.
pub fn mappings(
    values: &[String],
    metadata: &HarborDatasetMetadataLockV1,
) -> anyhow::Result<HashMap<String, String>> {
    repository_mappings(
        values,
        metadata.members().iter().map(|member| member.git_url()),
    )
}

/// Validates exact repository overrides against the owning lock's Git source URLs.
pub fn repository_mappings<'a>(
    values: &[String],
    urls: impl IntoIterator<Item = &'a str>,
) -> anyhow::Result<HashMap<String, String>> {
    let urls = urls.into_iter().collect::<HashSet<_>>();
    let mut mapped = HashMap::new();
    for value in values {
        let mut matches = urls.iter().filter_map(|url| {
            value
                .strip_prefix(*url)
                .and_then(|suffix| suffix.strip_prefix('='))
                .map(|path| (*url, path))
        });
        let (url, path) = matches.next().ok_or_else(|| {
            anyhow::anyhow!("--repository requires an exact locked URL=local-checkout mapping")
        })?;
        if matches.next().is_some() {
            anyhow::bail!("--repository mapping is ambiguous between locked URLs");
        }
        if path.is_empty()
            || !Path::new(path).is_dir()
            || mapped.insert(url.to_owned(), path.to_owned()).is_some()
        {
            anyhow::bail!("invalid or duplicate --repository mapping");
        }
    }
    Ok(mapped)
}

/// Checks the immutable Git commit shape accepted by the V1 registry contract.
pub fn is_git_commit_id_shape(revision: &str) -> bool {
    matches!(revision.len(), 40 | 64) && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Redacts userinfo, query and fragment from a URL for diagnostics. Cache
/// admission already requires a public URL with separate credentials, so a
/// parse failure only drops a possible scp-form user identity before the host.
#[cfg(unix)]
pub(crate) fn sanitized_url(value: &str) -> String {
    match url::Url::parse(value) {
        Ok(mut url) => {
            let _ = url.set_username("");
            let _ = url.set_password(None);
            url.set_query(None);
            url.set_fragment(None);
            url.into()
        }
        Err(_) => match value.split_once('@') {
            Some((userinfo, rest)) if !userinfo.contains('/') => rest.to_owned(),
            _ => value.to_owned(),
        },
    }
}

/// Removes ambient object/config routing before explicit pinned Git operations.
fn isolate_git(command: &mut Command) {
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("GIT_") {
            command.env_remove(key);
        }
    }
    command
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_COUNT", "0")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_ASKPASS", "")
        .env("SSH_ASKPASS", "")
        .env("GIT_NO_REPLACE_OBJECTS", "1")
        .env("GIT_NO_LAZY_FETCH", "1");
}

/// Creates a local registry Git command with ambient object/config routing removed.
pub fn registry_git(repository: &Path) -> Command {
    let mut command = Command::new("git");
    command.arg("-C").arg(repository);
    isolate_git(&mut command);
    command
}

/// Reads the complete bounded registry blob at an exact available Git commit.
pub fn read_registry_blob(repository: &Path, revision: &str) -> anyhow::Result<Vec<u8>> {
    // Preserve authored spelling in metadata, normalizing only Git object lookup.
    let revision = revision.to_ascii_lowercase();
    let repository = repository
        .canonicalize()
        .context("registry repository is unavailable")?;
    if !repository.is_dir() {
        anyhow::bail!("registry repository must be a directory");
    }
    let object_type = git_output_with_limit(
        registry_git(&repository).args(["cat-file", "-t", &revision]),
        64,
    )?;
    if !object_type.status.success() || object_type.stdout.trim_ascii() != b"commit" {
        anyhow::bail!("registry revision must name an available commit");
    }
    let blob = format!("{revision}:registry.json");
    let size = git_output_with_limit(
        registry_git(&repository).args(["cat-file", "-s", &blob]),
        64,
    )?;
    let size = std::str::from_utf8(size.stdout.trim_ascii())
        .ok()
        .and_then(|size| size.parse::<usize>().ok())
        .filter(|_| size.status.success())
        .ok_or_else(|| anyhow::anyhow!("pinned registry.json is unavailable"))?;
    let output = git_output_with_limit(registry_git(&repository).args(["show", &blob]), size)?;
    if !output.status.success() || output.stdout.len() != size {
        anyhow::bail!("pinned registry.json could not be read completely");
    }
    Ok(output.stdout)
}

/// Reads any bounded regular file without following a symlink.
/// The lock-specific context belongs to [`read_lock_document`].
pub fn read_bounded_lock(path: &Path, limit: u64) -> anyhow::Result<Vec<u8>> {
    #[cfg(not(unix))]
    {
        let _ = (path, limit);
        anyhow::bail!(
            "secure bounded file reads require a Unix host: {}",
            path.display()
        );
    }
    #[cfg(unix)]
    {
        use aiperf_core::fsio::artifact_file::BoundedReadError;
        use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
        read_no_follow_bounded(path, limit).map_err(|error| match error {
            // A swapped-in FIFO or a directory reaches `Open` as `InvalidData`;
            // keep the diagnosis that names the actual refusal rather than
            // reporting it as a generic open failure.
            BoundedReadError::Open(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                anyhow::anyhow!("{}: not a regular file", path.display())
            }
            BoundedReadError::Open(error) => {
                anyhow::Error::new(error).context(format!("unable to open {}", path.display()))
            }
            BoundedReadError::TooLarge { limit, .. } => {
                anyhow::anyhow!("{} exceeds {limit} bytes", path.display())
            }
            BoundedReadError::SizeChanged => {
                anyhow::anyhow!("{} changed size while being read", path.display())
            }
            BoundedReadError::Metadata(error) | BoundedReadError::Read(error) => {
                anyhow::Error::new(error).context(format!("reading {}", path.display()))
            }
        })
    }
}

#[cfg(not(unix))]
/// Refuses source publication on hosts without no-follow custody support.
pub fn write_new_lock(_path: &Path, _bytes: &[u8]) -> anyhow::Result<()> {
    anyhow::bail!("secure dataset lock writes require a Unix host")
}

#[cfg(unix)]
/// Publishes a lock atomically without replacing an existing output.
pub fn write_new_lock(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    write_new_lock_with_hook(path, bytes, || {})
}

#[cfg(unix)]
fn write_new_lock_with_hook(
    path: &Path,
    bytes: &[u8],
    before_publish: impl FnOnce(),
) -> anyhow::Result<()> {
    write_new_lock_with_hooks(path, bytes, before_publish, File::sync_all, unlink_staged)
}

#[cfg(unix)]
fn unlink_staged(directory: &File, temporary: &std::ffi::CStr) -> std::io::Result<()> {
    // SAFETY: the directory descriptor and NUL-terminated staging name remain live.
    if unsafe { libc::unlinkat(directory.as_raw_fd(), temporary.as_ptr(), 0) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(unix)]
fn write_new_lock_with_hooks(
    path: &Path,
    bytes: &[u8],
    before_publish: impl FnOnce(),
    sync_directory: impl FnOnce(&File) -> std::io::Result<()>,
    unlink: impl FnOnce(&File, &std::ffi::CStr) -> std::io::Result<()>,
) -> anyhow::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let directory = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(parent)
        .context("unable to open dataset lock output directory")?;
    let metadata = directory.metadata()?;
    // Another principal able to replace a directory entry could swap the
    // staging name between file.sync_all and linkat, despite the pinned FD.
    // A sticky directory already denies that rename to every principal but
    // the entry's owner and root, so `/tmp` and other sticky scratch roots
    // are accepted; a non-sticky group/other-writable one is refused.
    // SAFETY: geteuid has no preconditions.
    if !pinned_dir::is_trusted_directory(metadata.uid(), metadata.mode(), unsafe {
        libc::geteuid()
    }) {
        anyhow::bail!(
            "dataset lock output directory {} must be owned by this user or root and not writable \
             by group or others unless sticky; fix with: chmod 700 {}",
            parent.display(),
            parent.display()
        );
    }
    let name = path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("dataset lock output requires a filename"))?;
    let destination = CString::new(name.as_bytes()).context("invalid dataset lock filename")?;
    // O_EXCL is the collision detector: a taken name advances to the next
    // staging name instead of adopting or replacing the existing entry.
    let (temporary, descriptor) =
        aiperf_core::fsio::staging_name::create_staged("aiperf-lock", |name| {
            let name = CString::new(name).map_err(std::io::Error::other)?;
            // SAFETY: the pinned directory and one-component temporary name remain live.
            let descriptor = unsafe {
                libc::openat(
                    directory.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_WRONLY
                        | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_CLOEXEC
                        | libc::O_NOFOLLOW,
                    0o600,
                )
            };
            if descriptor < 0 {
                return Err(std::io::Error::last_os_error());
            }
            // SAFETY: openat returned a new descriptor owned exactly once by OwnedFd.
            Ok(unsafe { OwnedFd::from_raw_fd(descriptor) })
        })
        .context("unable to stage dataset lock in pinned directory")?;
    let temporary = CString::new(temporary)?;
    let mut file = File::from(descriptor);
    let mut published = false;
    let result = (|| -> anyhow::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        before_publish();
        // linkat is the atomic no-clobber publication point, relative to the
        // same opened directory even if its pathname is replaced.
        // SAFETY: the descriptor and both NUL-terminated names remain live.
        if unsafe {
            libc::linkat(
                directory.as_raw_fd(),
                temporary.as_ptr(),
                directory.as_raw_fd(),
                destination.as_ptr(),
                0,
            )
        } < 0
        {
            return Err(std::io::Error::last_os_error()).with_context(|| {
                format!(
                    "unable to publish dataset lock to {}; an existing file is never replaced",
                    path.display()
                )
            });
        }
        published = true;
        sync_directory(&directory).map_err(|error| {
            anyhow::anyhow!("dataset lock published, but directory durability is unknown: {error}")
        })
    })();
    if let Err(error) = unlink(&directory, &temporary) {
        return Err(match result {
            Ok(()) => {
                anyhow::anyhow!("dataset lock published, but staging cleanup failed: {error}")
            }
            Err(primary) => primary.context(format!(
                "staging cleanup also failed (published={published}): {error}"
            )),
        });
    }
    result
}

#[cfg(all(test, unix))]
mod tests {
    use super::{
        mappings, unlink_staged, write_new_lock, write_new_lock_with_hook,
        write_new_lock_with_hooks,
    };
    use crate::source::import::resolve_metadata_lock;
    use std::{fs::File, io, os::unix::fs::PermissionsExt};

    #[test]
    fn lock_staging_skips_occupied_names_without_touching_them() {
        let root = tempfile::tempdir().unwrap();
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let pid = std::process::id();
        let occupied: Vec<_> = (6_000..6_003)
            .map(|ordinal| {
                root.path()
                    .join(format!(".aiperf-lock.{pid}-{ordinal}.tmp"))
            })
            .collect();
        for path in &occupied {
            std::fs::write(path, b"foreign").unwrap();
        }
        let forced = aiperf_core::fsio::staging_name::force_ordinals_from(6_000);
        let output = root.path().join("lock.json");
        write_new_lock(&output, b"lock").unwrap();
        assert_eq!(forced.next_ordinal(), 6_004);
        assert_eq!(std::fs::read(&output).unwrap(), b"lock");
        for path in &occupied {
            assert_eq!(std::fs::read(path).unwrap(), b"foreign");
        }
    }

    #[test]
    fn concurrent_lock_publications_stage_under_distinct_names_and_leave_no_stage() {
        let root = tempfile::tempdir().unwrap();
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        std::thread::scope(|scope| {
            for index in 0..16 {
                let output = root.path().join(format!("lock-{index}.json"));
                scope.spawn(move || {
                    write_new_lock(&output, format!("lock {index}").as_bytes()).unwrap();
                });
            }
        });
        let mut names: Vec<_> = std::fs::read_dir(root.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        let expected: std::collections::BTreeSet<_> =
            (0..16).map(|index| format!("lock-{index}.json")).collect();
        assert_eq!(
            names
                .iter()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            expected
        );
        for index in 0..16 {
            assert_eq!(
                std::fs::read(root.path().join(format!("lock-{index}.json"))).unwrap(),
                format!("lock {index}").as_bytes()
            );
        }
    }

    #[test]
    fn contended_lock_output_has_one_winner_and_no_stage_leftovers() {
        let root = tempfile::tempdir().unwrap();
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let output = root.path().join("lock.json");
        let wins = std::thread::scope(|scope| {
            (0..8)
                .map(|index| {
                    let output = &output;
                    scope.spawn(move || write_new_lock(output, format!("w{index}").as_bytes()))
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|handle| handle.join().unwrap().is_ok())
                .filter(|won| *won)
                .count()
        });
        assert_eq!(wins, 1, "an existing lock is never replaced");
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
    }

    #[test]
    fn git_commit_shapes_accept_both_full_formats_only() {
        for length in [40, 64] {
            assert!(super::is_git_commit_id_shape(&"a".repeat(length)));
            assert!(super::is_git_commit_id_shape(&"A".repeat(length)));
            assert!(!super::is_git_commit_id_shape(&"g".repeat(length)));
        }
        for revision in ["main".to_owned(), "a".repeat(39), "a".repeat(63)] {
            assert!(!super::is_git_commit_id_shape(&revision));
        }
    }

    #[test]
    fn source_budgets_are_positive_without_a_corpus_ceiling() {
        super::validate_limits(u64::MAX, usize::MAX).unwrap();
        assert!(super::validate_limits(0, 1).is_err());
        assert!(super::validate_limits(1, 0).is_err());
    }

    #[test]
    fn unknown_lock_schema_names_the_tag_it_found() {
        // A lock from a newer aiperf must be diagnosable from the message
        // alone; "unknown dataset lock schema" does not say which tag was read.
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("lock.json");
        std::fs::write(&path, br#"{"schema":"harbor-dataset-lock-v999"}"#).unwrap();
        let error = super::read_lock_document(&path)
            .err()
            .expect("an unknown schema tag is refused");
        let message = error.to_string();
        assert!(message.contains(&path.display().to_string()), "{message}");
        assert!(
            message.contains("harbor-dataset-lock-v999"),
            "diagnostic must name the rejected schema tag: {message}"
        );
    }

    #[test]
    fn lock_read_refusals_name_the_file_they_rejected() {
        // An operator holding several candidate locks — or a script looping
        // over them — cannot tell which document was rejected from the reason
        // alone, and the reason is all these refusals carry.
        let root = tempfile::tempdir().unwrap();
        let empty = root.path().join("empty.json");
        let truncated = root.path().join("truncated.json");
        let directory = root.path().join("a-directory");
        std::fs::write(&empty, b"").unwrap();
        std::fs::write(
            &truncated,
            br#"{"schema": "harbor-dataset-metadata-lock-v1""#,
        )
        .unwrap();
        std::fs::create_dir(&directory).unwrap();
        for (label, path) in [
            ("empty", &empty),
            ("truncated", &truncated),
            ("directory", &directory),
        ] {
            let message = super::read_lock_document(path)
                .err()
                .unwrap_or_else(|| panic!("{label}: a malformed lock must be refused"))
                .to_string();
            assert!(
                message.contains(&path.display().to_string()),
                "{label}: the refusal must name the file it rejected: {message}"
            );
        }
    }

    #[test]
    fn schema_dispatched_lock_body_failures_name_the_source_file() {
        let root = tempfile::tempdir().unwrap();
        for (index, schema) in [
            "harbor-dataset-lock-v1",
            "harbor-dataset-lock-v2",
            "harbor-dataset-metadata-lock-v1",
        ]
        .into_iter()
        .enumerate()
        {
            let path = root.path().join(format!("body-{index}.json"));
            let body = format!(r#"{{"schema":"{schema}"}}"#);
            std::fs::write(&path, &body).unwrap();
            let error = super::read_lock_document(&path)
                .err()
                .expect("a recognized schema with a malformed body must refuse");
            let message = format!("{error:#}");
            assert!(message.contains(&path.display().to_string()), "{message}");
            assert!(message.contains("reading dataset lock"), "{message}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), body);
        }
    }

    #[test]
    fn an_undecodable_lock_names_the_file_and_the_decode_reason() {
        // The I/O refusal names the path and the unknown-tag arm names the
        // tag; the decode refusal must name the path too, or an operator
        // holding several locks cannot tell which one is broken.
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("broken-lock.json");
        std::fs::write(&path, b"not json at all").unwrap();
        let error = super::read_lock_document(&path)
            .err()
            .expect("an undecodable lock is refused");
        let message = error.to_string();
        assert!(
            message.contains(&path.display().to_string()),
            "diagnostic must name the offending lock: {message}"
        );
        assert!(
            message.contains("line 1"),
            "diagnostic must keep the decode reason: {message}"
        );
    }

    #[test]
    fn known_lock_schema_refusals_name_the_file_and_keep_the_reason() {
        for (schema, reason) in [
            ("harbor-dataset-lock-v1", "executable lock JSON"),
            ("harbor-dataset-lock-v2", "strict JSON"),
            (
                "harbor-dataset-metadata-lock-v1",
                "invalid metadata lock JSON",
            ),
        ] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("wrong-shape.json");
            std::fs::write(&path, serde_json::json!({"schema": schema}).to_string()).unwrap();
            let error = super::read_lock_document(&path).err().unwrap();
            let message = format!("{error:#}");
            assert!(message.contains(&path.display().to_string()), "{message}");
            assert!(message.contains(reason), "{message}");
        }
    }

    #[test]
    fn shared_bounded_reader_names_the_actual_condition_without_a_lock_subject() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("prepared-images.json");
        std::fs::write(&path, b"123").unwrap();
        let oversized = super::read_bounded_lock(&path, 2).unwrap_err().to_string();
        assert!(
            oversized.contains(&path.display().to_string()),
            "{oversized}"
        );
        assert!(oversized.contains("exceeds 2 bytes"), "{oversized}");
        assert!(!oversized.contains("regular file"), "{oversized}");
        assert!(!oversized.contains("dataset lock"), "{oversized}");
        let directory = super::read_bounded_lock(root.path(), 2)
            .unwrap_err()
            .to_string();
        assert!(directory.contains("not a regular file"), "{directory}");
        assert!(!directory.contains("dataset lock"), "{directory}");
    }

    #[test]
    fn bounded_reads_name_the_actual_subject_and_byte_budget() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("package-cache.tar");
        std::fs::write(&path, b"12345").unwrap();
        assert_eq!(super::read_bounded_lock(&path, 5).unwrap(), b"12345");
        let error = super::read_bounded_lock(&path, 4).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("{} exceeds 4 bytes", path.display())
        );
        let error = super::read_bounded_lock(root.path(), 4).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("{}: not a regular file", root.path().display())
        );
        let error = super::read_bounded_lock(&root.path().join("missing"), 4).unwrap_err();
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::NotFound
        );
    }

    #[test]
    fn lock_reads_retain_complete_documents_beyond_a_16_mib_ceiling() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("lock.json");
        let mut bytes = vec![b' '; (16 << 20) + 1];
        bytes.extend_from_slice(b"{}");
        std::fs::write(&output, &bytes).unwrap();
        assert_eq!(super::read_bounded_lock(&output, u64::MAX).unwrap(), bytes);
        assert!(super::read_bounded_lock(&output, 16 << 20).is_err());
    }

    #[test]
    fn existing_lock_is_not_replaced_or_left_with_staging_debris() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("lock.json");
        write_new_lock(&output, b"first").unwrap();
        assert!(write_new_lock(&output, b"second").is_err());
        assert_eq!(std::fs::read(&output).unwrap(), b"first");
        let entries = std::fs::read_dir(root.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<Vec<_>>();
        assert_eq!(entries, vec![std::ffi::OsString::from("lock.json")]);
    }

    #[test]
    fn a_lock_publication_race_names_and_preserves_the_destination() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("racing-lock.json");
        let error = write_new_lock_with_hook(&output, b"new lock", || {
            std::fs::write(&output, b"retained lock").unwrap();
        })
        .unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains(&output.display().to_string()), "{message}");
        assert!(
            message.contains("unable to publish dataset lock to"),
            "{message}"
        );
        assert_eq!(std::fs::read(&output).unwrap(), b"retained lock");
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
    }

    #[test]
    fn attacker_writable_directory_cannot_replace_staged_name() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("shared");
        std::fs::create_dir(&directory).unwrap();
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o777)).unwrap();
        let output = directory.join("lock.json");
        let error = write_new_lock_with_hook(&output, b"original", || {
            panic!("must reject before another writer can replace staging")
        })
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("not writable by group or others")
        );
        assert!(!output.exists());
        assert_eq!(std::fs::read_dir(directory).unwrap().count(), 0);
    }

    #[test]
    fn sticky_world_writable_directory_accepts_the_lock() {
        // `/tmp` is 1777: group/other-writable but sticky, so only an entry's
        // owner (or root) may rename the staging name. That is exactly the
        // hazard the write guards against, and the sticky bit already removes
        // it, so a shared scratch root must not be refused.
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("sticky");
        std::fs::create_dir(&directory).unwrap();
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o1777)).unwrap();
        let output = directory.join("lock.json");

        write_new_lock(&output, b"published").unwrap();

        assert_eq!(std::fs::read(&output).unwrap(), b"published");
        let entries = std::fs::read_dir(&directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<Vec<_>>();
        assert_eq!(entries, vec![std::ffi::OsString::from("lock.json")]);
    }

    #[test]
    fn post_publication_directory_sync_failure_reports_existing_output() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("lock.json");
        let error = write_new_lock_with_hooks(
            &output,
            b"published",
            || {},
            |_| Err(io::Error::other("injected directory sync failure")),
            unlink_staged,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("published, but directory durability is unknown")
        );
        assert_eq!(std::fs::read(&output).unwrap(), b"published");
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
    }

    #[test]
    fn post_publication_unlink_failure_reports_existing_output() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("lock.json");
        let error = write_new_lock_with_hooks(
            &output,
            b"published",
            || {},
            File::sync_all,
            |_, _| Err(io::Error::other("injected staging unlink failure")),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("published, but staging cleanup failed")
        );
        assert_eq!(std::fs::read(&output).unwrap(), b"published");
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 2);
    }

    #[test]
    fn output_parent_replacement_cannot_redirect_publication() {
        let root = tempfile::tempdir().unwrap();
        let original = root.path().join("original");
        let replacement = root.path().join("replacement");
        std::fs::create_dir(&original).unwrap();
        std::fs::create_dir(&replacement).unwrap();
        let moved = root.path().join("moved");
        let output = original.join("lock.json");
        write_new_lock_with_hook(&output, b"pinned", || {
            std::fs::rename(&original, &moved).unwrap();
            std::os::unix::fs::symlink(&replacement, &original).unwrap();
        })
        .unwrap();
        assert_eq!(std::fs::read(moved.join("lock.json")).unwrap(), b"pinned");
        assert!(!replacement.join("lock.json").exists());
    }

    #[test]
    fn repository_mapping_refuses_ambiguous_locked_url_prefixes() {
        let short = "https://example.invalid/tasks";
        let long = "https://example.invalid/tasks=release.git";
        let registry = serde_json::to_vec(&serde_json::json!([{
            "name": "synthetic", "version": "1.0", "description": "mapping fixture",
            "tasks": [
                {"name": "first", "git_url": short, "git_commit_id": "a".repeat(40), "path": "first"},
                {"name": "second", "git_url": long, "git_commit_id": "a".repeat(40), "path": "second"}
            ]
        }])).unwrap();
        let metadata = resolve_metadata_lock(
            &registry,
            "https://example.invalid/registry.git",
            &"b".repeat(40),
            "synthetic",
            "1.0",
        )
        .unwrap();
        let error = mappings(&[format!("{long}=/nonexistent=checkout")], &metadata).unwrap_err();
        assert!(error.to_string().contains("ambiguous between locked URLs"));
    }
}
