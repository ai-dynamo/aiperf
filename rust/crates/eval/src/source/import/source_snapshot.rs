// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Owned canonical source-tree snapshots for native evaluation packages.

#[cfg(unix)]
mod archive;

use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Component, Path},
    sync::{Arc, OnceLock},
};
#[cfg(unix)]
use std::{
    ffi::{CStr, CString, OsString},
    fs::Metadata,
    io::Seek,
    os::{
        fd::{AsRawFd, FromRawFd, IntoRawFd},
        unix::{
            ffi::{OsStrExt, OsStringExt},
            fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
        },
    },
};

use aiperf_core::digest::artifact_digest::ArtifactDigest;

use crate::model::wire::import::HarborImportError;

#[cfg(unix)]
const SOURCE_TREE_DOMAIN: &[u8] = b"aiperf-eval-source-tree-v1";
const EXECUTABLE_SOURCE_DOMAIN: &[u8] = b"aiperf-eval-executable-source-v1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ExecutableSourceView {
    PrimaryFile,
    WholeTree,
    // An admitted prebuilt environment may have no retained build-context entries.
    // This explicit projection never relaxes SelectedRoots' existence checks.
    EmptyTree,
    SelectedRoots(BTreeSet<SourcePath>),
}

impl ExecutableSourceView {
    pub(super) fn selected_roots<I, S>(roots: I) -> Result<Self, HarborImportError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let roots = roots
            .into_iter()
            .map(|root| SourcePath::parse(root.as_ref()))
            .collect::<Result<BTreeSet<_>, _>>()?;
        if roots.is_empty() {
            return Err(HarborImportError::InvalidPackage(
                "executable source view must select at least one root".to_owned(),
            ));
        }
        Ok(Self::SelectedRoots(roots))
    }
}

/// One owned source artifact acquired before package normalization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcquiredSource {
    primary_path: SourcePath,
    primary_bytes: Arc<[u8]>,
    artifact: SourceArtifact,
    local_root_name: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SourceArtifact {
    File(Arc<[u8]>),
    Tree(Arc<SourceTreeSnapshot>),
}

/// Captures a retained source tree and selects its immutable primary manifest.
pub fn acquire_source_tree(
    root: &Path,
    primary_path: &str,
) -> Result<AcquiredSource, HarborImportError> {
    AcquiredSource::tree(primary_path, SourceTreeSnapshot::capture(root)?)
}

/// Harbor Packager's default exclusion patterns, applied when a task tree has
/// no root `.gitignore` to replace them.
const DEFAULT_HARBOR_IGNORE_PATTERNS: &str = "__pycache__/\n*.pyc\n.DS_Store\n*.swp\n*.swo\n*~\n";

/// Builds one matcher per pattern line so a later ancestor exclusion can
/// override an earlier direct-file whitelist. An aggregate matcher's parent
/// helper instead stops at the first matching path, losing global pattern
/// order.
fn build_line_matchers(
    patterns: &str,
) -> Result<Vec<ignore::gitignore::Gitignore>, HarborImportError> {
    let mut ignores = Vec::new();
    for line in patterns.lines() {
        let mut builder = ignore::gitignore::GitignoreBuilder::new("");
        builder.add_line(None, line).map_err(|_| {
            HarborImportError::InvalidPackage("invalid task gitignore pattern".to_owned())
        })?;
        let pattern = builder.build().map_err(|_| {
            HarborImportError::InvalidPackage("invalid task gitignore patterns".to_owned())
        })?;
        if !pattern.is_empty() {
            ignores.push(pattern);
        }
    }
    Ok(ignores)
}

/// Returns the shared default-pattern matchers, compiled at most once per
/// process. Every task without a `.gitignore` applies the same constant
/// patterns, so per-member recompilation is pure overhead — glob compilation
/// and its debug logging — on large acquisitions.
fn default_line_matchers() -> Result<&'static [ignore::gitignore::Gitignore], HarborImportError> {
    static DEFAULT_MATCHERS: OnceLock<Vec<ignore::gitignore::Gitignore>> = OnceLock::new();
    if let Some(matchers) = DEFAULT_MATCHERS.get() {
        return Ok(matchers);
    }
    let matchers = build_line_matchers(DEFAULT_HARBOR_IGNORE_PATTERNS)?;
    Ok(DEFAULT_MATCHERS.get_or_init(|| matchers))
}

impl AcquiredSource {
    /// Creates a detached single-file package artifact.
    pub fn file(bytes: Vec<u8>) -> Self {
        let bytes = Arc::from(bytes);
        Self {
            primary_path: SourcePath("task.json".to_owned()),
            primary_bytes: Arc::clone(&bytes),
            artifact: SourceArtifact::File(bytes),
            local_root_name: None,
        }
    }

    pub(super) fn tree(
        primary_path: &str,
        tree: SourceTreeSnapshot,
    ) -> Result<Self, HarborImportError> {
        let primary_path = SourcePath::parse(primary_path)?;
        let primary_bytes = Arc::clone(tree.file_bytes(&primary_path)?);
        Ok(Self {
            primary_path,
            primary_bytes,
            artifact: SourceArtifact::Tree(Arc::new(tree)),
            local_root_name: None,
        })
    }

    pub(super) fn with_local_root_name(mut self, name: Option<String>) -> Self {
        self.local_root_name = name;
        self
    }

    pub(super) fn local_root_name(&self) -> Option<&str> {
        self.local_root_name.as_deref()
    }

    /// Returns the exact retained bytes of the package's primary manifest.
    pub fn primary_bytes(&self) -> &[u8] {
        &self.primary_bytes
    }

    /// Returns the provenance digest of the complete acquired artifact.
    pub fn source_digest(&self) -> ArtifactDigest {
        match &self.artifact {
            SourceArtifact::File(bytes) => ArtifactDigest::from_bytes(bytes),
            SourceArtifact::Tree(tree) => tree.digest(),
        }
    }

    /// Computes Harbor Packager's content SHA-256 from retained, unmodified bytes.
    ///
    /// Oracle: harbor-framework/harbor @ bf991e490394ef9c3250a6db2bc5cbda903cb4c3:
    /// four root files and recursive
    /// environment/tests/solution/steps inputs; root gitignore replaces defaults.
    /// PathSpec filters each collected path independently, with the last matching
    /// pattern winning across both the file and its directory ancestors.
    /// Modes and directories remain in the separate AIPerf source digest.
    /// This calculated content hash is not a publisher attestation.
    pub fn harbor_sha256(&self) -> Result<String, HarborImportError> {
        use sha2::{Digest, Sha256};
        let SourceArtifact::Tree(tree) = &self.artifact else {
            return Err(HarborImportError::InvalidPackage(
                "Harbor hash requires a task tree".to_owned(),
            ));
        };
        // A task `.gitignore` replaces the Packager defaults. The defaults are
        // a fixed constant shared by every such task, so their matchers are
        // compiled at most once per process; task patterns still build per call.
        let owned_matchers;
        let ignores: &[ignore::gitignore::Gitignore] = if self.contains_file(".gitignore") {
            let patterns = std::str::from_utf8(self.read(".gitignore")?).map_err(|_| {
                HarborImportError::InvalidPackage("task gitignore must be UTF-8".to_owned())
            })?;
            owned_matchers = build_line_matchers(patterns)?;
            &owned_matchers
        } else {
            default_line_matchers()?
        };
        let mut files = tree
            .entries
            .iter()
            .filter(|entry| {
                let path = entry.path.as_str();
                let is_ignored = || {
                    ignores
                        .iter()
                        .rev()
                        .find_map(|pattern| {
                            let matched = pattern.matched_path_or_any_parents(path, false);
                            (!matched.is_none()).then(|| matched.is_ignore())
                        })
                        .unwrap_or(false)
                };
                entry.kind == SourceEntryKind::File
                    && (matches!(
                        path,
                        "task.toml" | "instruction.md" | "README.md" | "trajectory.json"
                    ) || ["environment/", "tests/", "solution/", "steps/"]
                        .iter()
                        .any(|root| path.starts_with(root)))
                    && !is_ignored()
            })
            .collect::<Vec<_>>();
        files.sort_by(|a, b| a.path.cmp(&b.path));
        let mut outer = Sha256::new();
        for entry in files {
            outer.update(entry.path.as_str().as_bytes());
            outer.update([0]);
            let mut hex = [0_u8; 64];
            for (index, byte) in entry.payload.sha256.iter().enumerate() {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                hex[index * 2] = HEX[(byte >> 4) as usize];
                hex[index * 2 + 1] = HEX[(byte & 15) as usize];
            }
            outer.update(hex);
            outer.update(b"\n");
        }
        Ok(format!("{:x}", outer.finalize()))
    }

    /// Hashes every published archive file without reapplying Packager ignore rules.
    pub fn published_harbor_sha256(&self) -> Result<String, HarborImportError> {
        use sha2::{Digest, Sha256};
        let SourceArtifact::Tree(tree) = &self.artifact else {
            return Err(HarborImportError::InvalidPackage(
                "Harbor hash requires a task tree".to_owned(),
            ));
        };
        let mut files = tree
            .entries
            .iter()
            .filter(|entry| entry.kind == SourceEntryKind::File)
            .collect::<Vec<_>>();
        files.sort_by(|a, b| a.path.cmp(&b.path));
        let mut hash = Sha256::new();
        for entry in files {
            hash.update(entry.path.as_str().as_bytes());
            hash.update([0]);
            let mut hex = [0_u8; 64];
            for (index, byte) in entry.payload.sha256.iter().enumerate() {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                hex[index * 2] = HEX[(byte >> 4) as usize];
                hex[index * 2 + 1] = HEX[(byte & 15) as usize];
            }
            hash.update(hex);
            hash.update(b"\n");
        }
        Ok(format!("{:x}", hash.finalize()))
    }

    /// Returns retained file bytes and entry count, including empty directories.
    pub fn source_usage(&self) -> (u64, usize) {
        match &self.artifact {
            SourceArtifact::File(bytes) => (bytes.len() as u64, 1),
            SourceArtifact::Tree(tree) => (
                tree.entries.iter().map(|entry| entry.payload.length).sum(),
                tree.entries.len(),
            ),
        }
    }

    pub(super) fn primary_path(&self) -> &str {
        self.primary_path.as_str()
    }

    pub(super) const fn is_tree(&self) -> bool {
        matches!(&self.artifact, SourceArtifact::Tree(_))
    }

    /// Demand-load one explicitly requested file from immutable source custody.
    /// Opaque files remain disk-backed until this byte-oriented API is called.
    pub fn read(&self, relative_path: &str) -> Result<&[u8], HarborImportError> {
        match &self.artifact {
            SourceArtifact::File(_) if relative_path == self.primary_path.as_str() => {
                Ok(&self.primary_bytes)
            }
            SourceArtifact::File(_) => Err(HarborImportError::InvalidPackage(format!(
                "source file is missing: {relative_path:?}"
            ))),
            SourceArtifact::Tree(tree) => tree.read(relative_path),
        }
    }

    pub(crate) fn read_owned(&self, relative_path: &str) -> Result<Arc<[u8]>, HarborImportError> {
        match &self.artifact {
            SourceArtifact::File(_) if relative_path == self.primary_path.as_str() => {
                Ok(Arc::clone(&self.primary_bytes))
            }
            SourceArtifact::File(_) => Err(HarborImportError::InvalidPackage(format!(
                "source file is missing: {relative_path:?}"
            ))),
            SourceArtifact::Tree(tree) => tree.read_owned(relative_path),
        }
    }

    pub(crate) fn contains_file(&self, relative_path: &str) -> bool {
        match &self.artifact {
            SourceArtifact::File(_) => relative_path == self.primary_path.as_str(),
            SourceArtifact::Tree(tree) => tree.contains_file(relative_path),
        }
    }

    /// Returns whether a safe source-root-relative path exists in this snapshot.
    pub fn contains_path(&self, relative_path: &str) -> bool {
        match &self.artifact {
            SourceArtifact::File(_) => relative_path == self.primary_path.as_str(),
            SourceArtifact::Tree(tree) => tree.contains_path(relative_path),
        }
    }

    pub(super) fn contains_descendant(&self, root: &str) -> bool {
        match &self.artifact {
            SourceArtifact::Tree(tree) => tree.entries.iter().any(|entry| {
                entry.path.as_str() != root && Path::new(entry.path.as_str()).starts_with(root)
            }),
            SourceArtifact::File(_) => false,
        }
    }

    pub(super) fn executable_source_digest(
        &self,
        view: &ExecutableSourceView,
    ) -> Result<ArtifactDigest, HarborImportError> {
        match (view, &self.artifact) {
            (ExecutableSourceView::PrimaryFile, SourceArtifact::File(_)) => digest_file_entry(
                EXECUTABLE_SOURCE_DOMAIN,
                &self.primary_path,
                &self.primary_bytes,
            ),
            (ExecutableSourceView::PrimaryFile, SourceArtifact::Tree(tree)) => {
                tree.project_digest(std::iter::once(self.primary_path.as_str()))
            }
            (ExecutableSourceView::WholeTree, SourceArtifact::Tree(tree)) => {
                digest_entries(EXECUTABLE_SOURCE_DOMAIN, &tree.entries)
            }
            (ExecutableSourceView::EmptyTree, SourceArtifact::Tree(_)) => {
                digest_entries(EXECUTABLE_SOURCE_DOMAIN, &[])
            }
            (ExecutableSourceView::SelectedRoots(roots), SourceArtifact::Tree(tree)) => {
                tree.project_source_digest(roots)
            }
            (
                ExecutableSourceView::WholeTree
                | ExecutableSourceView::EmptyTree
                | ExecutableSourceView::SelectedRoots(_),
                _,
            ) => Err(HarborImportError::InvalidPackage(
                "single-file source cannot expose a tree view".to_owned(),
            )),
        }
    }

    /// Archive one captured subtree without reading the mutable source filesystem.
    /// File bytes, modes and empty directories come only from the admitted snapshot.
    /// The archive root is `.`; no sibling (including tests/solution) is included.
    pub fn archive_subtree(&self, root: &str) -> Result<Vec<u8>, HarborImportError> {
        let root = SourcePath::parse(root)?;
        let SourceArtifact::Tree(tree) = &self.artifact else {
            return Err(HarborImportError::InvalidPackage(
                "source has no environment tree".into(),
            ));
        };
        let mut archive = tar::Builder::new(Vec::new());
        let mut found = false;
        let prefix = format!("{}/", root.as_str());
        for entry in &tree.entries {
            let path = entry.path.as_str();
            let relative = if path == root.as_str() {
                "."
            } else if let Some(relative) = path.strip_prefix(&prefix) {
                relative
            } else {
                continue;
            };
            found = true;
            let mut header = tar::Header::new_gnu();
            header.set_mode(entry.mode);
            header.set_uid(0);
            header.set_gid(0);
            header.set_mtime(0);
            match entry.kind {
                SourceEntryKind::Directory => {
                    header.set_entry_type(tar::EntryType::Directory);
                    header.set_size(0);
                }
                SourceEntryKind::File => {
                    header.set_entry_type(tar::EntryType::Regular);
                    header.set_size(entry.payload.length);
                }
            }
            header.set_cksum();
            archive
                .append_data(&mut header, relative, entry.payload.reader())
                .map_err(|_| {
                    HarborImportError::InvalidPackage("encoding captured environment tree".into())
                })?;
        }
        if !found {
            return Err(HarborImportError::InvalidPackage(
                "source subtree is absent".into(),
            ));
        }
        archive.into_inner().map_err(|_| {
            HarborImportError::InvalidPackage("finishing captured environment tree".into())
        })
    }

    /// Writes a retained source artifact into an existing empty private directory.
    pub fn materialize_into(&self, destination: &Path) -> io::Result<()> {
        match &self.artifact {
            SourceArtifact::Tree(tree) => tree.materialize_into(destination),
            SourceArtifact::File(_) => {
                ensure_empty_directory(destination)?;
                let target = destination.join(self.primary_path.as_str());
                let mut file = OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(&target)?;
                file.write_all(&self.primary_bytes)?;
                set_path_mode(&target, 0o644)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SourcePath(String);

impl SourcePath {
    pub(super) fn from_relative_path(path: &Path) -> Result<Self, HarborImportError> {
        if path.as_os_str().is_empty()
            || path
                .components()
                .any(|component| !matches!(component, Component::Normal(_)))
        {
            return Err(HarborImportError::InvalidPackage(format!(
                "source entry path must be nonempty and relative: {}",
                path.display()
            )));
        }
        let path = path.to_str().ok_or_else(|| {
            HarborImportError::InvalidPackage("source entry path must be valid UTF-8".to_owned())
        })?;
        Ok(Self(path.to_owned()))
    }

    pub(super) fn parse(path: &str) -> Result<Self, HarborImportError> {
        Self::from_relative_path(Path::new(path))
    }

    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SourceEntryKind {
    Directory,
    File,
}

impl SourceEntryKind {
    const fn tag(self) -> u8 {
        match self {
            Self::Directory => 0,
            Self::File => 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SourceEntry {
    path: SourcePath,
    kind: SourceEntryKind,
    mode: u32,
    payload: Arc<SourcePayload>,
}

/// A span in an anonymous private spool. Only explicitly parsed files acquire a
/// byte cache; identity and materialization stream without populating that cache.
struct SourcePayload {
    spool: Arc<File>,
    offset: u64,
    length: u64,
    checksum: blake3::Hash,
    sha256: [u8; 32],
    bytes: OnceLock<Result<Arc<[u8]>, HarborImportError>>,
}

impl std::fmt::Debug for SourcePayload {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SourcePayload")
            .field("length", &self.length)
            .finish_non_exhaustive()
    }
}

impl PartialEq for SourcePayload {
    fn eq(&self, other: &Self) -> bool {
        if self.length != other.length
            || self.checksum != other.checksum
            || self.sha256 != other.sha256
        {
            return false;
        }
        if Arc::ptr_eq(&self.spool, &other.spool) && self.offset == other.offset {
            return true;
        }
        // Compare content, not spool identity or whether metadata was parsed.
        let compare = || -> io::Result<bool> {
            let mut left = self.reader();
            let mut right = other.reader();
            let mut a = [0_u8; 64 * 1024];
            let mut b = [0_u8; 64 * 1024];
            let mut remaining = self.length;
            while remaining > 0 {
                let count = remaining.min(a.len() as u64) as usize;
                left.read_exact(&mut a[..count])?;
                right.read_exact(&mut b[..count])?;
                if a[..count] != b[..count] {
                    return Ok(false);
                }
                remaining -= count as u64;
            }
            Ok(true)
        };
        compare().unwrap_or(false)
    }
}

impl Eq for SourcePayload {}

impl SourcePayload {
    #[cfg(unix)]
    fn empty(spool: &Arc<File>) -> Arc<Self> {
        use sha2::Digest as _;
        Arc::new(Self {
            spool: Arc::clone(spool),
            offset: 0,
            length: 0,
            checksum: blake3::hash(&[]),
            sha256: sha2::Sha256::digest([]).into(),
            bytes: OnceLock::new(),
        })
    }

    fn reader(&self) -> SourcePayloadReader<'_> {
        SourcePayloadReader {
            payload: self,
            position: 0,
            checksum: blake3::Hasher::new(),
        }
    }

    fn bytes(&self) -> Result<&Arc<[u8]>, HarborImportError> {
        self.bytes
            .get_or_init(|| {
                let length = usize::try_from(self.length).map_err(|_| {
                    HarborImportError::Unavailable(
                        "requested source metadata is not addressable".to_owned(),
                    )
                })?;
                let mut bytes = Vec::new();
                bytes.try_reserve_exact(length).map_err(|_| {
                    HarborImportError::Unavailable(
                        "requested source metadata allocation failed".to_owned(),
                    )
                })?;
                self.reader()
                    .read_to_end(&mut bytes)
                    .map_err(payload_error)?;
                Ok(Arc::from(bytes))
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// Positional reads avoid a shared seek cursor across cloned snapshots.
struct SourcePayloadReader<'a> {
    payload: &'a SourcePayload,
    position: u64,
    checksum: blake3::Hasher,
}

impl Read for SourcePayloadReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        let remaining = self.payload.length - self.position;
        if remaining == 0 {
            return Ok(0);
        }
        let count = remaining.min(buffer.len() as u64) as usize;
        let offset = self
            .payload
            .offset
            .checked_add(self.position)
            .ok_or_else(|| io::Error::other("source spool offset overflow"))?;
        let read = read_spool_at(&self.payload.spool, &mut buffer[..count], offset)?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "captured source payload is incomplete",
            ));
        }
        self.checksum.update(&buffer[..read]);
        self.position += read as u64;
        if self.position == self.payload.length && self.checksum.finalize() != self.payload.checksum
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "captured source payload changed",
            ));
        }
        Ok(read)
    }
}

#[cfg(unix)]
fn read_spool_at(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt as _;
    file.read_at(buffer, offset)
}

#[cfg(not(unix))]
fn read_spool_at(_: &File, _: &mut [u8], _: u64) -> io::Result<usize> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "source spools require Unix capture",
    ))
}

fn payload_error(error: io::Error) -> HarborImportError {
    HarborImportError::Unavailable(format!("captured source payload: {error}"))
}

impl SourceEntry {
    #[cfg(all(test, unix))]
    pub(super) fn path(&self) -> &SourcePath {
        &self.path
    }

    #[cfg(all(test, unix))]
    pub(super) const fn kind(&self) -> SourceEntryKind {
        self.kind
    }

    #[cfg(all(test, unix))]
    pub(super) const fn mode(&self) -> u32 {
        self.mode
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SourceTreeSnapshot {
    entries: Vec<SourceEntry>,
    digest: ArtifactDigest,
}

impl SourceTreeSnapshot {
    #[cfg(unix)]
    pub(super) fn capture(root: &Path) -> Result<Self, HarborImportError> {
        Self::capture_with_hook(root, &mut |_relative_path: &Path| {}, false).map(|(tree, _)| tree)
    }

    #[cfg(unix)]
    pub(super) fn capture_with_root_name(
        root: &Path,
    ) -> Result<(Self, Option<String>), HarborImportError> {
        Self::capture_with_hook(root, &mut |_relative_path: &Path| {}, true)
    }

    #[cfg(not(unix))]
    pub(super) fn capture(root: &Path) -> Result<Self, HarborImportError> {
        Err(HarborImportError::Unavailable(format!(
            "secure source-tree capture requires a Unix host: {}",
            root.display()
        )))
    }

    #[cfg(not(unix))]
    pub(super) fn capture_with_root_name(
        root: &Path,
    ) -> Result<(Self, Option<String>), HarborImportError> {
        Err(HarborImportError::Unavailable(format!(
            "secure source-tree capture requires a Unix host: {}",
            root.display()
        )))
    }

    #[cfg(all(test, unix))]
    fn capture_with_before_open(
        root: &Path,
        mut before_open: impl FnMut(&Path),
    ) -> Result<Self, HarborImportError> {
        Self::capture_with_hook(root, &mut before_open, false).map(|(tree, _)| tree)
    }

    #[cfg(unix)]
    fn capture_with_hook<F>(
        root: &Path,
        before_open: &mut F,
        needs_root_name: bool,
    ) -> Result<(Self, Option<String>), HarborImportError>
    where
        F: FnMut(&Path),
    {
        let path_metadata = fs::symlink_metadata(root).map_err(|error| {
            HarborImportError::Unavailable(format!("{}: {error}", root.display()))
        })?;
        if !path_metadata.file_type().is_dir() {
            return Err(HarborImportError::InvalidPackage(format!(
                "source tree root must be a directory: {}",
                root.display()
            )));
        }
        let root_directory = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(root)
            .map_err(|error| {
                HarborImportError::Unavailable(format!("{}: {error}", root.display()))
            })?;
        let opened_metadata = root_directory.metadata().map_err(|error| {
            HarborImportError::Unavailable(format!("{}: {error}", root.display()))
        })?;
        if !same_opened_object(&path_metadata, &opened_metadata)
            || !opened_metadata.file_type().is_dir()
        {
            return Err(source_changed_error(Path::new(".")));
        }

        // Anonymous custody has no pathname that an author can replace after capture.
        let spool = tempfile::tempfile().map_err(payload_error)?;
        // Do not rely on creation defaults or the caller's umask: restrict the
        // opened inode before placing any source bytes in it.
        spool
            .set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(payload_error)?;
        let spool = Arc::new(spool);
        let mut entries = Vec::new();
        Self::capture_directory(
            &root_directory,
            Path::new(""),
            &spool,
            &mut entries,
            before_open,
        )?;
        entries.sort_by(|left, right| left.path.cmp(&right.path));
        let digest = digest_entries(SOURCE_TREE_DOMAIN, &entries)?;
        let root_name = if needs_root_name {
            let resolved = fs::canonicalize(root).map_err(|error| {
                HarborImportError::Unavailable(format!("{}: {error}", root.display()))
            })?;
            let resolved_metadata = fs::metadata(&resolved).map_err(|error| {
                HarborImportError::Unavailable(format!("{}: {error}", resolved.display()))
            })?;
            if !same_opened_object(&opened_metadata, &resolved_metadata) {
                return Err(source_changed_error(Path::new(".")));
            }
            resolved
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
        } else {
            None
        };
        Ok((Self { entries, digest }, root_name))
    }

    #[cfg(unix)]
    fn capture_directory<F>(
        directory: &File,
        relative_directory: &Path,
        spool: &Arc<File>,
        entries: &mut Vec<SourceEntry>,
        before_open: &mut F,
    ) -> Result<(), HarborImportError>
    where
        F: FnMut(&Path),
    {
        let before = directory
            .metadata()
            .map_err(|error| source_unavailable_error(relative_directory, error))?;
        let children = read_directory(directory)
            .map_err(|error| source_unavailable_error(relative_directory, error))?;
        for child in children {
            let relative = relative_directory.join(&child.name);
            let source_path = SourcePath::from_relative_path(&relative)?;
            if !is_supported_directory_entry_type(child.entry_type) {
                return Err(unsupported_source_entry_error(&source_path));
            }
            before_open(&relative);
            let mut opened = open_source_entry(directory, &child.name, &source_path)?;
            let metadata = opened
                .metadata()
                .map_err(|error| source_unavailable_error(&relative, error))?;
            if (child.inode != 0 && child.inode != metadata.ino())
                || !directory_entry_type_matches(child.entry_type, &metadata)
            {
                return Err(source_changed_error(&relative));
            }
            if metadata.file_type().is_dir() {
                entries.push(SourceEntry {
                    path: source_path,
                    kind: SourceEntryKind::Directory,
                    mode: 0o755,
                    payload: SourcePayload::empty(spool),
                });
                Self::capture_directory(&opened, &relative, spool, entries, before_open)?;
            } else if metadata.file_type().is_file() {
                let mode = if metadata.permissions().mode() & 0o111 == 0 {
                    0o644
                } else {
                    0o755
                };
                let payload = capture_source_file(&mut opened, &relative, metadata.len(), spool)?;
                let after = opened
                    .metadata()
                    .map_err(|error| source_unavailable_error(&relative, error))?;
                if metadata_fingerprint(&metadata) != metadata_fingerprint(&after) {
                    return Err(source_changed_error(&relative));
                }
                entries.push(SourceEntry {
                    path: source_path,
                    kind: SourceEntryKind::File,
                    mode,
                    payload,
                });
            } else {
                return Err(unsupported_source_entry_error(&source_path));
            }
        }
        let after = directory
            .metadata()
            .map_err(|error| source_unavailable_error(relative_directory, error))?;
        if metadata_fingerprint(&before) != metadata_fingerprint(&after) {
            return Err(source_changed_error(relative_directory));
        }
        Ok(())
    }

    #[cfg(all(test, unix))]
    pub(super) fn entries(&self) -> &[SourceEntry] {
        &self.entries
    }

    pub(super) fn read(&self, relative_path: &str) -> Result<&[u8], HarborImportError> {
        let relative_path = SourcePath::parse(relative_path)?;
        self.file_bytes(&relative_path).map(AsRef::as_ref)
    }

    fn read_owned(&self, relative_path: &str) -> Result<Arc<[u8]>, HarborImportError> {
        let relative_path = SourcePath::parse(relative_path)?;
        self.file_bytes(&relative_path).map(Arc::clone)
    }

    pub(super) fn contains_file(&self, relative_path: &str) -> bool {
        SourcePath::parse(relative_path).is_ok_and(|path| {
            self.entries
                .binary_search_by(|entry| entry.path.cmp(&path))
                .ok()
                .is_some_and(|index| self.entries[index].kind == SourceEntryKind::File)
        })
    }

    fn contains_path(&self, relative_path: &str) -> bool {
        SourcePath::parse(relative_path).is_ok_and(|relative_path| {
            self.entries
                .binary_search_by(|entry| entry.path.cmp(&relative_path))
                .is_ok()
        })
    }

    fn file_bytes(&self, relative_path: &SourcePath) -> Result<&Arc<[u8]>, HarborImportError> {
        self.entries
            .binary_search_by(|entry| entry.path.cmp(relative_path))
            .ok()
            .and_then(|index| self.entries.get(index))
            .filter(|entry| entry.kind == SourceEntryKind::File)
            .ok_or_else(|| {
                HarborImportError::InvalidPackage(format!(
                    "source file is missing: {:?}",
                    relative_path.as_str()
                ))
            })?
            .payload
            .bytes()
    }

    pub(super) fn digest(&self) -> ArtifactDigest {
        self.digest.clone()
    }

    pub(super) fn project_digest<I, S>(&self, roots: I) -> Result<ArtifactDigest, HarborImportError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let roots = roots
            .into_iter()
            .map(|root| SourcePath::parse(root.as_ref()))
            .collect::<Result<BTreeSet<_>, _>>()?;
        self.project_source_digest(&roots)
    }

    fn project_source_digest(
        &self,
        roots: &BTreeSet<SourcePath>,
    ) -> Result<ArtifactDigest, HarborImportError> {
        if roots.is_empty()
            || roots
                .iter()
                .any(|root| !self.entries.iter().any(|entry| entry.path == *root))
        {
            return Err(HarborImportError::InvalidPackage(
                "source projection root is missing".to_owned(),
            ));
        }
        let selected = self
            .entries
            .iter()
            .filter(|entry| {
                roots.iter().any(|root| {
                    Path::new(entry.path.as_str()).starts_with(Path::new(root.as_str()))
                })
            })
            .cloned()
            .collect::<Vec<_>>();
        digest_entries(EXECUTABLE_SOURCE_DOMAIN, &selected)
    }

    pub(super) fn materialize_into(&self, destination: &Path) -> io::Result<()> {
        ensure_empty_directory(destination)?;
        for entry in self
            .entries
            .iter()
            .filter(|entry| entry.kind == SourceEntryKind::Directory)
        {
            let target = destination.join(entry.path.as_str());
            ensure_real_parent(destination, &target)?;
            fs::create_dir(&target)?;
            set_path_mode(&target, entry.mode)?;
        }
        for entry in self
            .entries
            .iter()
            .filter(|entry| entry.kind == SourceEntryKind::File)
        {
            let target = destination.join(entry.path.as_str());
            ensure_real_parent(destination, &target)?;
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&target)?;
            io::copy(&mut entry.payload.reader(), &mut file)?;
            set_path_mode(&target, entry.mode)?;
            file.sync_all()?;
        }
        Ok(())
    }
}

/// Stream source bytes into anonymous custody, enforcing the supplied exact length.
/// Filesystem callers separately check inode fingerprints; source budgets stay with callers.
#[cfg(unix)]
fn capture_source_file(
    source: &mut impl Read,
    relative: &Path,
    expected_length: u64,
    spool: &Arc<File>,
) -> Result<Arc<SourcePayload>, HarborImportError> {
    use sha2::{Digest, Sha256};
    let mut writer = spool.as_ref();
    let offset = writer.stream_position().map_err(payload_error)?;
    let mut source = source.take(expected_length.saturating_add(1));
    let mut checksum = blake3::Hasher::new();
    let mut sha256 = Sha256::new();
    let mut length = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = match source.read(&mut buffer) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result.map_err(|error| source_unavailable_error(relative, error))?,
        };
        if read == 0 {
            break;
        }
        length = length
            .checked_add(read as u64)
            .ok_or_else(|| source_changed_error(relative))?;
        if length > expected_length {
            return Err(source_changed_error(relative));
        }
        writer.write_all(&buffer[..read]).map_err(payload_error)?;
        checksum.update(&buffer[..read]);
        sha256.update(&buffer[..read]);
    }
    if length != expected_length {
        return Err(source_changed_error(relative));
    }
    Ok(Arc::new(SourcePayload {
        spool: Arc::clone(spool),
        offset,
        length,
        checksum: checksum.finalize(),
        sha256: sha256.finalize().into(),
        bytes: OnceLock::new(),
    }))
}

#[cfg(unix)]
#[derive(Debug)]
struct EnumeratedSourceEntry {
    name: OsString,
    inode: u64,
    entry_type: u8,
}

#[cfg(unix)]
struct DirectoryStream(*mut libc::DIR);

#[cfg(unix)]
impl DirectoryStream {
    fn open(directory: &File) -> io::Result<Self> {
        let descriptor = directory.try_clone()?.into_raw_fd();
        // SAFETY: `descriptor` is a valid owned directory descriptor. On success,
        // `fdopendir` takes ownership and `DirectoryStream::drop` closes it.
        let stream = unsafe { libc::fdopendir(descriptor) };
        if stream.is_null() {
            let error = io::Error::last_os_error();
            // SAFETY: `fdopendir` did not take ownership on failure, so rebuilding
            // the `File` transfers the still-owned descriptor back to RAII cleanup.
            drop(unsafe { File::from_raw_fd(descriptor) });
            return Err(error);
        }
        Ok(Self(stream))
    }

    /// Enumerates every entry, sorted by name for deterministic capture order.
    fn read_entries(&mut self) -> io::Result<Vec<EnumeratedSourceEntry>> {
        let mut entries = Vec::new();
        loop {
            set_errno(0);
            // SAFETY: `self.0` remains a live `DIR*` owned by this stream, and the
            // returned pointer is consumed before the next `readdir` call.
            let entry = unsafe { libc::readdir(self.0) };
            if entry.is_null() {
                let error = current_errno();
                if error == 0 {
                    break;
                }
                return Err(io::Error::from_raw_os_error(error));
            }
            // SAFETY: POSIX guarantees that `d_name` is NUL-terminated for the
            // lifetime of the current directory entry.
            let name = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()) }.to_bytes();
            if name == b"." || name == b".." {
                continue;
            }
            entries.push(EnumeratedSourceEntry {
                name: OsString::from_vec(name.to_vec()),
                // SAFETY: `entry` is non-null and valid until the next readdir.
                inode: unsafe { (*entry).d_ino as u64 },
                // SAFETY: same as for `d_ino`; copy the value before advancing.
                entry_type: unsafe { (*entry).d_type },
            });
        }
        entries.sort_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
        Ok(entries)
    }
}

#[cfg(unix)]
impl Drop for DirectoryStream {
    fn drop(&mut self) {
        // SAFETY: this stream uniquely owns the live `DIR*` returned by fdopendir.
        let _ = unsafe { libc::closedir(self.0) };
    }
}

#[cfg(unix)]
fn read_directory(directory: &File) -> io::Result<Vec<EnumeratedSourceEntry>> {
    DirectoryStream::open(directory)?.read_entries()
}

#[cfg(unix)]
fn open_source_entry(
    directory: &File,
    name: &std::ffi::OsStr,
    source_path: &SourcePath,
) -> Result<File, HarborImportError> {
    let name = CString::new(name.as_bytes()).map_err(|_| {
        HarborImportError::InvalidPackage(format!(
            "source entry name contains NUL: {:?}",
            source_path.as_str()
        ))
    })?;
    // SAFETY: `directory` is a live directory descriptor and `name` is a
    // NUL-terminated single directory-entry name. O_NOFOLLOW prevents the final
    // component from becoming a link traversal between enumeration and open.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        )
    };
    if descriptor < 0 {
        let error = io::Error::last_os_error();
        return Err(match error.raw_os_error() {
            Some(libc::ELOOP | libc::ENOENT | libc::ENOTDIR | libc::ESTALE) => {
                source_changed_error(Path::new(source_path.as_str()))
            }
            _ => HarborImportError::Unavailable(format!("{}: {error}", source_path.as_str())),
        });
    }
    // SAFETY: a successful `openat` returns one new owned descriptor.
    Ok(unsafe { File::from_raw_fd(descriptor) })
}

#[cfg(unix)]
fn is_supported_directory_entry_type(entry_type: u8) -> bool {
    entry_type == libc::DT_UNKNOWN || entry_type == libc::DT_DIR || entry_type == libc::DT_REG
}

#[cfg(unix)]
fn directory_entry_type_matches(entry_type: u8, metadata: &Metadata) -> bool {
    entry_type == libc::DT_UNKNOWN
        || (entry_type == libc::DT_DIR && metadata.file_type().is_dir())
        || (entry_type == libc::DT_REG && metadata.file_type().is_file())
}

#[cfg(unix)]
fn same_opened_object(before: &Metadata, after: &Metadata) -> bool {
    before.dev() == after.dev()
        && before.ino() == after.ino()
        && before.file_type().is_dir() == after.file_type().is_dir()
        && before.file_type().is_file() == after.file_type().is_file()
}

#[cfg(unix)]
fn metadata_fingerprint(metadata: &Metadata) -> (u64, u64, u32, u64, i64, i64, i64, i64) {
    (
        metadata.dev(),
        metadata.ino(),
        metadata.mode(),
        metadata.size(),
        metadata.mtime(),
        metadata.mtime_nsec(),
        metadata.ctime(),
        metadata.ctime_nsec(),
    )
}

#[cfg(unix)]
fn unsupported_source_entry_error(source_path: &SourcePath) -> HarborImportError {
    HarborImportError::InvalidPackage(format!(
        "source entry must be a regular file or directory: {}",
        source_path.as_str()
    ))
}

#[cfg(unix)]
fn source_changed_error(relative_path: &Path) -> HarborImportError {
    HarborImportError::InvalidPackage(format!(
        "source entry changed during acquisition or became a link: {}",
        relative_path.display()
    ))
}

#[cfg(unix)]
fn source_unavailable_error(relative_path: &Path, error: io::Error) -> HarborImportError {
    HarborImportError::Unavailable(format!("{}: {error}", relative_path.display()))
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn errno_pointer() -> *mut libc::c_int {
    // SAFETY: libc exposes the calling thread's errno location on these targets.
    unsafe { libc::__errno_location() }
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
fn errno_pointer() -> *mut libc::c_int {
    // SAFETY: libc exposes the calling thread's errno location on these targets.
    unsafe { libc::__error() }
}

#[cfg(unix)]
fn set_errno(value: libc::c_int) {
    // SAFETY: `errno_pointer` returns this thread's writable errno cell.
    unsafe { *errno_pointer() = value };
}

#[cfg(unix)]
fn current_errno() -> libc::c_int {
    // SAFETY: `errno_pointer` returns this thread's readable errno cell.
    unsafe { *errno_pointer() }
}

fn ensure_empty_directory(destination: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(destination)?;
    if !metadata.file_type().is_dir() || fs::read_dir(destination)?.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "source materialization destination must be an empty directory",
        ));
    }
    Ok(())
}

fn ensure_real_parent(root: &Path, target: &Path) -> io::Result<()> {
    let parent = target.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "source entry has no materialization parent",
        )
    })?;
    if !parent.starts_with(root) || !fs::symlink_metadata(parent)?.file_type().is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "source entry parent is not a real directory",
        ));
    }
    Ok(())
}

#[cfg(unix)]
fn set_path_mode(path: &Path, mode: u32) -> io::Result<()> {
    fs::set_permissions(path, fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
fn set_path_mode(_: &Path, _: u32) -> io::Result<()> {
    Ok(())
}

fn digest_entries(
    domain: &[u8],
    entries: &[SourceEntry],
) -> Result<ArtifactDigest, HarborImportError> {
    let mut hash = blake3::Hasher::new();
    append_digest_bytes(&mut hash, domain);
    hash.update(&(entries.len() as u64).to_le_bytes());
    let mut buffer = [0_u8; 64 * 1024];
    for entry in entries {
        append_digest_bytes(&mut hash, entry.path.as_str().as_bytes());
        hash.update(&[entry.kind.tag()]);
        hash.update(&entry.mode.to_le_bytes());
        hash.update(&entry.payload.length.to_le_bytes());
        let mut reader = entry.payload.reader();
        loop {
            let read = match reader.read(&mut buffer) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => result.map_err(payload_error)?,
            };
            if read == 0 {
                break;
            }
            hash.update(&buffer[..read]);
        }
    }
    finish_digest(hash)
}

fn digest_file_entry(
    domain: &[u8],
    path: &SourcePath,
    bytes: &[u8],
) -> Result<ArtifactDigest, HarborImportError> {
    let mut hash = blake3::Hasher::new();
    append_digest_bytes(&mut hash, domain);
    hash.update(&1_u64.to_le_bytes());
    append_digest_bytes(&mut hash, path.as_str().as_bytes());
    hash.update(&[SourceEntryKind::File.tag()]);
    hash.update(&0o644_u32.to_le_bytes());
    append_digest_bytes(&mut hash, bytes);
    finish_digest(hash)
}

fn append_digest_bytes(hash: &mut blake3::Hasher, value: &[u8]) {
    hash.update(&(value.len() as u64).to_le_bytes());
    hash.update(value);
}

fn finish_digest(hash: blake3::Hasher) -> Result<ArtifactDigest, HarborImportError> {
    ArtifactDigest::parse(format!("blake3:{}", hash.finalize().to_hex()))
        .map_err(|error| HarborImportError::InvalidPackage(error.to_string()))
}

#[cfg(all(test, unix))]
mod tests {
    use std::{
        cell::Cell,
        ffi::OsString,
        fs,
        os::{
            unix::ffi::OsStringExt,
            unix::fs::{PermissionsExt, symlink},
        },
        path::Path,
        process::Command,
    };

    use super::{SourceEntryKind, SourcePath, SourceTreeSnapshot, read_directory};
    use crate::model::wire::import::HarborImportError;

    #[test]
    fn explicit_empty_tree_preserves_required_projection_root_validation() {
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join("task.toml"), b"retained manifest").unwrap();
        let source = super::AcquiredSource::tree(
            "task.toml",
            SourceTreeSnapshot::capture(root.path()).unwrap(),
        )
        .unwrap();
        assert!(super::ExecutableSourceView::selected_roots(std::iter::empty::<&str>()).is_err());
        let missing = super::ExecutableSourceView::selected_roots(["environment"]).unwrap();
        assert!(matches!(
            source.executable_source_digest(&missing),
            Err(HarborImportError::InvalidPackage(reason)) if reason == "source projection root is missing"
        ));
        let absent = source
            .executable_source_digest(&super::ExecutableSourceView::EmptyTree)
            .unwrap();
        assert_eq!(
            absent,
            super::digest_entries(super::EXECUTABLE_SOURCE_DOMAIN, &[]).unwrap()
        );
        assert_ne!(
            absent,
            source
                .executable_source_digest(&super::ExecutableSourceView::WholeTree)
                .unwrap()
        );
        assert!(
            super::AcquiredSource::file(b"single file".to_vec())
                .executable_source_digest(&super::ExecutableSourceView::EmptyTree)
                .is_err()
        );
    }

    #[test]
    fn opaque_payloads_remain_spooled_through_identity_and_materialization() {
        use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join("environment")).unwrap();
        fs::write(root.path().join("task.toml"), b"manifest").unwrap();
        let length = 8 * 1024 * 1024 + 11;
        let mut original = fs::File::create(root.path().join("environment/input.bin")).unwrap();
        original.set_len(length).unwrap();
        original.write_all(b"begin").unwrap();
        original.seek(SeekFrom::End(-3)).unwrap();
        original.write_all(b"end").unwrap();
        drop(original);
        let snapshot = SourceTreeSnapshot::capture(root.path()).unwrap();
        assert!(
            snapshot
                .entries
                .iter()
                .all(|entry| entry.payload.bytes.get().is_none())
        );
        let source = super::AcquiredSource::tree("task.toml", snapshot).unwrap();
        let super::SourceArtifact::Tree(tree) = &source.artifact else {
            panic!("tree");
        };
        let opaque = &tree
            .entries
            .iter()
            .find(|entry| entry.path.as_str() == "environment/input.bin")
            .unwrap()
            .payload;
        assert!(source.contains_file("environment/input.bin"));
        assert_eq!(source.source_usage().0, length + 8);
        let full = source.source_digest();
        let projected = source
            .executable_source_digest(&super::ExecutableSourceView::WholeTree)
            .unwrap();
        let harbor = source.harbor_sha256().unwrap();
        assert!(opaque.bytes.get().is_none());
        fs::remove_file(root.path().join("environment/input.bin")).unwrap();
        let output = tempfile::tempdir().unwrap();
        source.materialize_into(output.path()).unwrap();
        let mut file = fs::File::open(output.path().join("environment/input.bin")).unwrap();
        assert_eq!(file.metadata().unwrap().len(), length);
        let mut edge = [0_u8; 5];
        file.read_exact(&mut edge).unwrap();
        assert_eq!(&edge, b"begin");
        file.seek(SeekFrom::End(-3)).unwrap();
        file.read_exact(&mut edge[..3]).unwrap();
        assert_eq!(&edge[..3], b"end");
        assert_eq!(source.source_digest(), full);
        assert_eq!(
            source
                .executable_source_digest(&super::ExecutableSourceView::WholeTree)
                .unwrap(),
            projected
        );
        assert_eq!(source.harbor_sha256().unwrap(), harbor);
        assert!(opaque.bytes.get().is_none());
        assert_eq!(&*source.read_owned("task.toml").unwrap(), b"manifest");
    }

    #[test]
    fn streamed_digest_matches_the_original_canonical_byte_encoding() {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join("environment")).unwrap();
        fs::write(root.path().join("environment/input"), b"payload").unwrap();
        fs::write(root.path().join("task.toml"), b"manifest").unwrap();
        let snapshot = SourceTreeSnapshot::capture(root.path()).unwrap();
        let mut canonical = Vec::new();
        let append = |target: &mut Vec<u8>, value: &[u8]| {
            target.extend_from_slice(&(value.len() as u64).to_le_bytes());
            target.extend_from_slice(value);
        };
        append(&mut canonical, super::SOURCE_TREE_DOMAIN);
        canonical.extend_from_slice(&3_u64.to_le_bytes());
        for (path, tag, mode, bytes) in [
            ("environment", 0_u8, 0o755_u32, &b""[..]),
            ("environment/input", 1, 0o644, &b"payload"[..]),
            ("task.toml", 1, 0o644, &b"manifest"[..]),
        ] {
            append(&mut canonical, path.as_bytes());
            canonical.push(tag);
            canonical.extend_from_slice(&mode.to_le_bytes());
            append(&mut canonical, bytes);
        }
        assert_eq!(
            snapshot.digest(),
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(&canonical)
        );
        use sha2::{Digest as _, Sha256};
        let source = super::AcquiredSource::tree("task.toml", snapshot.clone()).unwrap();
        let mut harbor = Sha256::new();
        for (path, bytes) in [
            ("environment/input", &b"payload"[..]),
            ("task.toml", &b"manifest"[..]),
        ] {
            harbor.update(path.as_bytes());
            harbor.update([0]);
            harbor.update(format!("{:x}", Sha256::digest(bytes)).as_bytes());
            harbor.update(b"\n");
        }
        assert_eq!(
            source.harbor_sha256().unwrap(),
            format!("{:x}", harbor.finalize())
        );
        let other = SourceTreeSnapshot::capture(root.path()).unwrap();
        snapshot.read("task.toml").unwrap();
        assert_eq!(
            snapshot, other,
            "demand caches and spool placement are not identity"
        );
    }

    #[test]
    fn default_harbor_ignore_matchers_are_shared_and_still_exclude() {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir_all(root.path().join("environment/__pycache__")).unwrap();
        fs::write(root.path().join("task.toml"), b"manifest").unwrap();
        fs::write(root.path().join("environment/input.py"), b"payload").unwrap();
        fs::write(root.path().join("environment/cache.pyc"), b"compiled").unwrap();
        fs::write(
            root.path().join("environment/__pycache__/mod.pyc"),
            b"compiled",
        )
        .unwrap();
        let first = super::AcquiredSource::tree(
            "task.toml",
            SourceTreeSnapshot::capture(root.path()).unwrap(),
        )
        .unwrap();
        let second = super::AcquiredSource::tree(
            "task.toml",
            SourceTreeSnapshot::capture(root.path()).unwrap(),
        )
        .unwrap();

        let first_hash = first.harbor_sha256().unwrap();
        let second_hash = second.harbor_sha256().unwrap();
        assert_eq!(first_hash, second_hash);
        let shared = super::default_line_matchers().unwrap();
        assert!(
            std::ptr::eq(
                shared.as_ptr(),
                super::default_line_matchers().unwrap().as_ptr()
            ),
            "the default matchers are built once and shared"
        );

        // Default exclusions still apply: only task.toml and the authored
        // input fixture enter the Packager content hash.
        use sha2::{Digest as _, Sha256};
        let mut expected = Sha256::new();
        for (path, bytes) in [
            ("environment/input.py", &b"payload"[..]),
            ("task.toml", &b"manifest"[..]),
        ] {
            expected.update(path.as_bytes());
            expected.update([0]);
            expected.update(format!("{:x}", Sha256::digest(bytes)).as_bytes());
            expected.update(b"\n");
        }
        assert_eq!(first_hash, format!("{:x}", expected.finalize()));
    }

    #[test]
    fn spool_lifetime_and_corruption_are_owned_not_path_borrowed() {
        use std::io::Read as _;
        use std::os::unix::fs::{FileExt as _, MetadataExt as _};
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join("data"), b"payload").unwrap();
        let snapshot = SourceTreeSnapshot::capture(root.path()).unwrap();
        let metadata = snapshot.entries[0].payload.spool.metadata().unwrap();
        assert_eq!(
            metadata.nlink(),
            0,
            "anonymous custody has no replaceable pathname"
        );
        assert_eq!(metadata.mode() & 0o077, 0, "spool is owner-private");
        let weak = std::sync::Arc::downgrade(&snapshot.entries[0].payload.spool);
        let clone = snapshot.clone();
        drop(snapshot);
        let payload = &clone.entries[0].payload;
        let mut first = payload.reader();
        let mut second = payload.reader();
        let mut a = [0_u8; 7];
        let mut b = [0_u8; 7];
        first.read_exact(&mut a[..3]).unwrap();
        second.read_exact(&mut b[..2]).unwrap();
        first.read_exact(&mut a[3..]).unwrap();
        second.read_exact(&mut b[2..]).unwrap();
        assert_eq!(&a, b"payload");
        assert_eq!(a, b, "readers do not share a seek cursor");
        drop(first);
        drop(second);
        payload.spool.write_at(b"X", payload.offset).unwrap();
        assert!(clone.read("data").is_err());
        assert!(clone.project_digest(["data"]).is_err());
        let output = tempfile::tempdir().unwrap();
        assert!(clone.materialize_into(output.path()).is_err());
        drop(clone);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn capture_detects_both_growth_and_shrink_against_the_opened_measurement() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("data");
        fs::write(&path, b"payload").unwrap();
        for measured in [6, 8] {
            let mut file = fs::File::open(&path).unwrap();
            let spool = std::sync::Arc::new(tempfile::tempfile().unwrap());
            assert!(
                super::capture_source_file(&mut file, Path::new("data"), measured, &spool).is_err()
            );
        }
    }

    #[test]
    fn directory_enumeration_reads_and_sorts_every_entry() {
        let temporary = tempfile::tempdir().unwrap();
        fs::write(temporary.path().join("two"), b"2").unwrap();
        fs::create_dir(temporary.path().join("dir")).unwrap();
        fs::write(temporary.path().join("one"), b"1").unwrap();

        let entries = read_directory(&fs::File::open(temporary.path()).unwrap()).unwrap();

        let names = entries
            .iter()
            .map(|entry| entry.name.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            [
                OsString::from("dir"),
                OsString::from("one"),
                OsString::from("two")
            ]
        );
    }

    #[test]
    fn capture_retains_every_authored_tree_entry() {
        // Capture retains every authored entry, matching the oracle's full
        // checkout copy.
        let root = tempfile::tempdir().unwrap();
        for index in 0..10_001 {
            fs::write(root.path().join(format!("entry-{index:05}")), b"").unwrap();
        }

        let snapshot = SourceTreeSnapshot::capture(root.path()).unwrap();

        assert_eq!(snapshot.entries().len(), 10_001);
    }

    #[cfg(unix)]
    #[test]
    fn capture_orders_entries_and_normalizes_modes_independent_of_creation_order() {
        let first = tempfile::tempdir().unwrap();
        fs::create_dir_all(first.path().join("environment/nested/empty")).unwrap();
        fs::create_dir_all(first.path().join("tests")).unwrap();
        fs::write(first.path().join("tests/helper.sh"), b"#!/bin/sh\nexit 0\n").unwrap();
        fs::write(first.path().join("environment/context.txt"), b"context\n").unwrap();
        fs::set_permissions(
            first.path().join("tests/helper.sh"),
            fs::Permissions::from_mode(0o711),
        )
        .unwrap();

        let second = tempfile::tempdir().unwrap();
        fs::create_dir_all(second.path().join("tests")).unwrap();
        fs::create_dir_all(second.path().join("environment/nested/empty")).unwrap();
        fs::write(second.path().join("environment/context.txt"), b"context\n").unwrap();
        fs::write(
            second.path().join("tests/helper.sh"),
            b"#!/bin/sh\nexit 0\n",
        )
        .unwrap();
        fs::set_permissions(
            second.path().join("tests/helper.sh"),
            fs::Permissions::from_mode(0o755),
        )
        .unwrap();

        let first = SourceTreeSnapshot::capture(first.path()).unwrap();
        let second = SourceTreeSnapshot::capture(second.path()).unwrap();
        let entries = first
            .entries()
            .iter()
            .map(|entry| (entry.path().as_str(), entry.kind(), entry.mode()))
            .collect::<Vec<_>>();

        assert_eq!(
            entries,
            vec![
                ("environment", SourceEntryKind::Directory, 0o755),
                ("environment/context.txt", SourceEntryKind::File, 0o644),
                ("environment/nested", SourceEntryKind::Directory, 0o755),
                (
                    "environment/nested/empty",
                    SourceEntryKind::Directory,
                    0o755,
                ),
                ("tests", SourceEntryKind::Directory, 0o755),
                ("tests/helper.sh", SourceEntryKind::File, 0o755),
            ]
        );
        assert_eq!(first.digest(), second.digest());
    }

    #[test]
    fn empty_directories_and_executable_bits_independently_change_the_tree_digest() {
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join("helper.sh"), b"exit 0\n").unwrap();
        let plain = SourceTreeSnapshot::capture(root.path()).unwrap().digest();

        fs::create_dir(root.path().join("empty")).unwrap();
        let with_empty = SourceTreeSnapshot::capture(root.path()).unwrap().digest();
        assert_ne!(plain, with_empty);

        fs::set_permissions(
            root.path().join("helper.sh"),
            fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        let executable = SourceTreeSnapshot::capture(root.path()).unwrap().digest();
        assert_ne!(with_empty, executable);
    }

    #[test]
    fn snapshot_reads_projects_and_materializes_after_origin_mutation_and_deletion() {
        let origin = tempfile::tempdir().unwrap();
        fs::create_dir_all(origin.path().join("environment/empty")).unwrap();
        fs::create_dir_all(origin.path().join("tests")).unwrap();
        fs::write(
            origin.path().join("environment/context.txt"),
            b"original context\n",
        )
        .unwrap();
        fs::write(origin.path().join("tests/test.sh"), b"#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(
            origin.path().join("tests/test.sh"),
            fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        let snapshot = SourceTreeSnapshot::capture(origin.path()).unwrap();
        let digest = snapshot.digest();
        let environment_digest = snapshot.project_digest(["environment"]).unwrap();

        fs::write(origin.path().join("environment/context.txt"), b"mutated\n").unwrap();
        fs::remove_dir_all(origin.path().join("tests")).unwrap();
        fs::remove_dir_all(origin.path().join("environment")).unwrap();

        assert_eq!(
            snapshot.read("environment/context.txt").unwrap(),
            b"original context\n"
        );
        assert_eq!(snapshot.digest(), digest);
        assert_eq!(
            snapshot.project_digest(["environment"]).unwrap(),
            environment_digest
        );

        let materialized = tempfile::tempdir().unwrap();
        snapshot.materialize_into(materialized.path()).unwrap();
        assert_eq!(
            fs::read(materialized.path().join("environment/context.txt")).unwrap(),
            b"original context\n"
        );
        assert!(materialized.path().join("environment/empty").is_dir());
        assert_eq!(
            fs::metadata(materialized.path().join("tests/test.sh"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
    }

    #[test]
    fn captured_root_name_refuses_a_swapped_parent_alias() {
        let root = tempfile::tempdir().unwrap();
        let first = root.path().join("first");
        let second = root.path().join("second");
        fs::create_dir_all(first.join("child")).unwrap();
        fs::create_dir_all(second.join("child")).unwrap();
        fs::write(first.join("marker"), b"first").unwrap();
        fs::write(second.join("marker"), b"second").unwrap();
        let alias = root.path().join("alias");
        symlink(first.join("child"), &alias).unwrap();
        let swapped = Cell::new(false);
        let result = SourceTreeSnapshot::capture_with_hook(
            &alias.join(".."),
            &mut |_| {
                if !swapped.replace(true) {
                    fs::remove_file(&alias).unwrap();
                    symlink(second.join("child"), &alias).unwrap();
                }
            },
            true,
        );
        assert!(swapped.get());
        assert!(matches!(result, Err(HarborImportError::InvalidPackage(_))));
    }

    #[test]
    fn snapshot_rejects_links_special_entries_non_utf8_and_escaping_paths() {
        let symlink_root = tempfile::tempdir().unwrap();
        fs::write(symlink_root.path().join("target"), b"target").unwrap();
        symlink("target", symlink_root.path().join("link")).unwrap();
        assert!(SourceTreeSnapshot::capture(symlink_root.path()).is_err());

        let special_root = tempfile::tempdir().unwrap();
        assert!(
            Command::new("mkfifo")
                .arg(special_root.path().join("fifo"))
                .status()
                .unwrap()
                .success()
        );
        assert!(SourceTreeSnapshot::capture(special_root.path()).is_err());

        let non_utf8_root = tempfile::tempdir().unwrap();
        let non_utf8 = OsString::from_vec(vec![b'n', b'o', b'n', 0xff]);
        fs::write(non_utf8_root.path().join(non_utf8), b"bytes").unwrap();
        assert!(SourceTreeSnapshot::capture(non_utf8_root.path()).is_err());

        assert!(SourcePath::from_relative_path(Path::new("../escape")).is_err());
        assert!(SourcePath::from_relative_path(Path::new("/absolute")).is_err());
        assert!(SourcePath::from_relative_path(Path::new("")).is_err());
    }

    #[test]
    fn snapshot_rejects_file_swapped_to_an_outside_symlink_before_open() {
        let origin = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let source_file = origin.path().join("source.txt");
        let outside_file = outside.path().join("outside.txt");
        fs::write(&source_file, b"source bytes\n").unwrap();
        fs::write(&outside_file, b"outside bytes must never be captured\n").unwrap();
        let did_swap = Cell::new(false);

        let result = SourceTreeSnapshot::capture_with_before_open(origin.path(), |relative| {
            if relative == Path::new("source.txt") {
                fs::remove_file(&source_file).unwrap();
                symlink(&outside_file, &source_file).unwrap();
                did_swap.set(true);
            }
        });

        assert!(did_swap.get(), "the adversarial swap hook must run");
        assert!(matches!(result, Err(HarborImportError::InvalidPackage(_))));
    }
}
