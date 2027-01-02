// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Descriptor-relative private data operations. No kernel symlink traversal.

use crate::model::wire::task::protocol::MemberKind;
use crate::runs::trial::{ArtifactMember, ArtifactOutcome, ArtifactPayload, CollectedArtifact};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, VecDeque},
    ffi::{CString, OsStr, OsString},
    fs::{File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt},
        },
    },
    path::{Component, Path, PathBuf},
};

mod mtime;

const CHUNK: usize = 64 * 1024;
#[cfg(target_os = "linux")]
const DIRECTORY_ACCESS: i32 = libc::O_PATH;
#[cfg(any(
    target_vendor = "apple",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "solaris",
    target_os = "illumos",
    target_os = "aix"
))]
const DIRECTORY_ACCESS: i32 = libc::O_SEARCH;
#[cfg(not(any(
    target_os = "linux",
    target_vendor = "apple",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "solaris",
    target_os = "illumos",
    target_os = "aix"
)))]
const DIRECTORY_ACCESS: i32 = libc::O_RDONLY;

fn refused() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "private artifact authority refused",
    )
}
#[derive(Debug)]
struct HostAuthorityBoundary;
impl std::fmt::Display for HostAuthorityBoundary {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        output.write_str("artifact lookup requires controller-host authority")
    }
}
impl std::error::Error for HostAuthorityBoundary {}
fn host_authority_boundary() -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, HostAuthorityBoundary)
}
pub(crate) fn is_host_authority_boundary(error: &io::Error) -> bool {
    error
        .get_ref()
        .is_some_and(|cause| cause.is::<HostAuthorityBoundary>())
}
fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid private artifact inventory",
    )
}
fn name(value: &OsStr) -> io::Result<CString> {
    CString::new(value.as_bytes()).map_err(|_| invalid())
}
fn syscall(result: i32) -> io::Result<()> {
    if result == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
fn descriptor(result: i32) -> io::Result<File> {
    if result == -1 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a successful openat returns a fresh owned descriptor.
    Ok(unsafe { File::from_raw_fd(result) })
}
fn kind(mode: libc::mode_t) -> io::Result<MemberKind> {
    match mode & libc::S_IFMT {
        libc::S_IFREG => Ok(MemberKind::File),
        libc::S_IFDIR => Ok(MemberKind::Dir),
        libc::S_IFLNK => Ok(MemberKind::Symlink),
        _ => Err(refused()),
    }
}

pub(crate) struct Directory(pub(crate) File);
impl Directory {
    pub(crate) fn open(path: &Path) -> io::Result<Self> {
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
            .map(Self)
    }
    pub(crate) fn clone(&self) -> io::Result<Self> {
        self.0.try_clone().map(Self)
    }
    pub(crate) fn sync(&self) -> io::Result<()> {
        // Reopen only this owned directory descriptor's fixed '.', not a path.
        self.child_readable()?.sync_all()
    }
    fn child_readable(&self) -> io::Result<File> {
        // SAFETY: '.' names this held directory; no task link text participates.
        descriptor(unsafe {
            libc::openat(
                self.0.as_raw_fd(),
                c".".as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        })
    }
    pub(crate) fn remove_directory(&self, leaf: &OsStr) -> io::Result<()> {
        let leaf = name(leaf)?;
        // SAFETY: removes only the named empty directory entry, never follows it.
        syscall(unsafe { libc::unlinkat(self.0.as_raw_fd(), leaf.as_ptr(), libc::AT_REMOVEDIR) })
    }
    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    pub(crate) fn install_directory(&self, staging: &OsStr, destination: &OsStr) -> io::Result<()> {
        // Reserve once. No reader can accept this empty reservation: the caller
        // publishes the expected seal only after the completed rename and fsync.
        let reservation = self.mkdir(destination, 0o700)?;
        let expected = reservation.0.metadata()?;
        let actual = self.metadata(destination)?.ok_or_else(refused)?;
        if actual.st_dev as u64 != expected.dev() || actual.st_ino as u64 != expected.ino() {
            return Err(refused());
        }
        let staging = name(staging)?;
        let destination = name(destination)?;
        // SAFETY: both single-component names are under the same private parent.
        // renameat installs the complete directory, not individual visible files.
        let result = syscall(unsafe {
            libc::renameat(
                self.0.as_raw_fd(),
                staging.as_ptr(),
                self.0.as_raw_fd(),
                destination.as_ptr(),
            )
        });
        if result.is_err()
            && self
                .metadata(OsStr::from_bytes(destination.as_bytes()))?
                .is_some_and(|stat| {
                    stat.st_dev as u64 == expected.dev() && stat.st_ino as u64 == expected.ino()
                })
        {
            let _ = self.remove_directory(OsStr::from_bytes(destination.as_bytes()));
        }
        result
    }
    pub(crate) fn child(&self, leaf: &OsStr) -> io::Result<Self> {
        let leaf = name(leaf)?;
        // SAFETY: parent is an owned directory and leaf is NUL-free. Never follow.
        descriptor(unsafe {
            libc::openat(
                self.0.as_raw_fd(),
                leaf.as_ptr(),
                DIRECTORY_ACCESS | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        })
        .map(Self)
    }
    pub(crate) fn mkdir(&self, leaf: &OsStr, mode: u32) -> io::Result<Self> {
        let encoded = name(leaf)?;
        // SAFETY: fixed parent descriptor and a NUL-free single component.
        syscall(unsafe {
            libc::mkdirat(self.0.as_raw_fd(), encoded.as_ptr(), mode as libc::mode_t)
        })?;
        self.child(leaf)
    }
    pub(crate) fn metadata(&self, leaf: &OsStr) -> io::Result<Option<libc::stat>> {
        let leaf = name(leaf)?;
        let mut stat = std::mem::MaybeUninit::uninit();
        // SAFETY: stat is initialized only when fstatat succeeds; link is not followed.
        let result = unsafe {
            libc::fstatat(
                self.0.as_raw_fd(),
                leaf.as_ptr(),
                stat.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if result == -1 {
            let error = io::Error::last_os_error();
            return if error.kind() == io::ErrorKind::NotFound {
                Ok(None)
            } else {
                Err(error)
            };
        }
        // SAFETY: successful fstatat initialized stat.
        Ok(Some(unsafe { stat.assume_init() }))
    }
    pub(crate) fn create_file(&self, leaf: &OsStr) -> io::Result<File> {
        self.create_file_mode(leaf, 0o600)
    }
    fn create_file_mode(&self, leaf: &OsStr, mode: u32) -> io::Result<File> {
        let leaf = name(leaf)?;
        // SAFETY: single checked component; create-new and no-follow are indivisible.
        descriptor(unsafe {
            libc::openat(
                self.0.as_raw_fd(),
                leaf.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                mode as libc::c_uint,
            )
        })
    }
    pub(crate) fn regular(&self, leaf: &OsStr, writable: bool) -> io::Result<File> {
        let leaf = name(leaf)?;
        // SAFETY: no-follow pins the final inode; fstat below checks its type.
        let file = descriptor(unsafe {
            libc::openat(
                self.0.as_raw_fd(),
                leaf.as_ptr(),
                (if writable {
                    libc::O_WRONLY
                } else {
                    libc::O_RDONLY
                }) | libc::O_NOFOLLOW
                    | libc::O_CLOEXEC
                    | libc::O_NONBLOCK,
            )
        })?;
        if !file.metadata()?.is_file() {
            return Err(refused());
        }
        Ok(file)
    }
    pub(crate) fn unlink(&self, leaf: &OsStr) -> io::Result<()> {
        let leaf = name(leaf)?;
        // SAFETY: unlinkat removes the directory entry itself, never its target.
        syscall(unsafe { libc::unlinkat(self.0.as_raw_fd(), leaf.as_ptr(), 0) })
    }
    fn symlink(&self, leaf: &OsStr, target: &[u8]) -> io::Result<()> {
        let leaf = name(leaf)?;
        let target = CString::new(target).map_err(|_| invalid())?;
        // SAFETY: target is uninterpreted data; symlinkat is new-only at this parent.
        syscall(unsafe { libc::symlinkat(target.as_ptr(), self.0.as_raw_fd(), leaf.as_ptr()) })
    }
    fn link(&self, source: &OsStr, destination: &Directory, leaf: &OsStr) -> io::Result<()> {
        let source = name(source)?;
        let leaf = name(leaf)?;
        // SAFETY: both parents are owned directory handles. No AT_SYMLINK_FOLLOW:
        // a hardlink to a symlink aliases the link inode, not its target.
        syscall(unsafe {
            libc::linkat(
                self.0.as_raw_fd(),
                source.as_ptr(),
                destination.0.as_raw_fd(),
                leaf.as_ptr(),
                0,
            )
        })
    }
    fn mode(&self, mode: u32) -> io::Result<()> {
        // SAFETY: '.' is a fixed directory entry relative to this already-owned
        // directory, never attacker-supplied link text (also works with O_PATH).
        syscall(unsafe {
            libc::fchmodat(self.0.as_raw_fd(), c".".as_ptr(), mode as libc::mode_t, 0)
        })
    }
    fn json(&self, leaf: &OsStr, value: &Value) -> io::Result<()> {
        let mut file = self.create_file(leaf)?;
        serde_json::to_writer(&mut file, value).map_err(io::Error::other)?;
        file.sync_all()
    }
}

struct Node {
    device: u64,
    inode: u64,
    kind: MemberKind,
    source: Option<String>,
    target: Option<Vec<u8>>,
}
impl Node {
    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    fn matches(&self, stat: &libc::stat) -> bool {
        self.device == stat.st_dev as u64
            && self.inode == stat.st_ino as u64
            && kind(stat.st_mode).ok() == Some(self.kind)
    }
}
struct Address {
    parent: Option<Directory>,
    leaf: OsString,
    path: PathBuf,
}
impl Address {
    fn parent(&self) -> io::Result<&Directory> {
        self.parent
            .as_ref()
            .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Policy {
    Copy,
    Data,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TreeKind {
    Declared,
    VerifierFiles,
    Projection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ManifestEffect {
    Empty,
    Written,
    WriteFailed,
    AuthorityBoundary,
}

pub(crate) struct Tree {
    trial: Directory,
    root: Directory,
    inventories: Directory,
    purpose: TreeKind,
    host_root: PathBuf,
    nodes: BTreeMap<PathBuf, Node>,
    directory_modes: BTreeMap<PathBuf, u32>,
}
impl Tree {
    pub(crate) fn create(trial: &Path, purpose: TreeKind) -> io::Result<Self> {
        let trial_fd = Directory::open(trial)?;
        let (data, inventory) = match purpose {
            TreeKind::Declared => ("artifacts", "artifact-inventory"),
            TreeKind::VerifierFiles => ("verifier-files", "verifier-inventory"),
            TreeKind::Projection => ("files", "inventory"),
        };
        let root = trial_fd.mkdir(OsStr::new(data), 0o700)?;
        let inventories = trial_fd.mkdir(OsStr::new(inventory), 0o700)?;
        let host_root = trial.join(data).canonicalize()?;
        let path_metadata = std::fs::symlink_metadata(&host_root)?;
        let held = root.0.metadata()?;
        if !held.is_dir()
            || held.dev() != path_metadata.dev()
            || held.ino() != path_metadata.ino()
            || held.mode() & 0o077 != 0
        {
            return Err(refused());
        }
        Ok(Self {
            trial: trial_fd,
            root,
            inventories,
            purpose,
            host_root,
            nodes: BTreeMap::new(),
            directory_modes: BTreeMap::new(),
        })
    }

    /// Uses held directory authority and an originally retained absolute link-interpretation label.
    pub(crate) fn create_at(trial: &File, label: &Path, purpose: TreeKind) -> io::Result<Self> {
        if !label.is_absolute() {
            return Err(invalid());
        }
        let trial_fd = Directory(trial.try_clone()?);
        let (data, inventory) = match purpose {
            TreeKind::Declared => ("artifacts", "artifact-inventory"),
            TreeKind::VerifierFiles => ("verifier-files", "verifier-inventory"),
            TreeKind::Projection => ("files", "inventory"),
        };
        let root = trial_fd.mkdir(OsStr::new(data), 0o700)?;
        let inventories = trial_fd.mkdir(OsStr::new(inventory), 0o700)?;
        let host_root = label.join(data);
        let held = root.0.metadata()?;
        if !held.is_dir() || held.mode() & 0o077 != 0 {
            return Err(refused());
        }
        Ok(Self {
            trial: trial_fd,
            root,
            inventories,
            purpose,
            host_root,
            nodes: BTreeMap::new(),
            directory_modes: BTreeMap::new(),
        })
    }
    pub(crate) fn finish(&self) -> io::Result<()> {
        // Populate children before applying restrictive final directory modes.
        // No host permission-bypass capability is assumed by this writer.
        let mut modes: Vec<_> = self.directory_modes.iter().collect();
        modes.sort_by(|(left, _), (right, _)| {
            right
                .components()
                .count()
                .cmp(&left.components().count())
                .then_with(|| left.cmp(right))
        });
        for (path, mode) in modes {
            self.directory(path)?.ok_or_else(invalid)?.mode(*mode)?;
        }
        Ok(())
    }
    pub(crate) fn write_verifier_manifest(&self, value: &Value) -> io::Result<()> {
        if self.purpose != TreeKind::VerifierFiles {
            return Err(invalid());
        }
        self.trial.json(OsStr::new("verifier-files.json"), value)
    }

    /// Harbor reads and rewrites the same contained final inode. This preserves
    /// a manifest symlink and all hardlink aliases without kernel link traversal.
    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    pub(crate) fn append_manifest(
        &mut self,
        new: &[crate::runs::trial::artifact::manifest::Entry],
    ) -> io::Result<ManifestEffect> {
        let address = match self.resolve(
            Path::new("manifest.json"),
            true,
            false,
            true,
            Path::new(""),
            0o755,
        ) {
            Ok(address) => address,
            Err(error) if is_host_authority_boundary(&error) => {
                return Ok(ManifestEffect::AuthorityBoundary);
            }
            Err(error)
                if error.raw_os_error().is_some() || error.kind() == io::ErrorKind::NotFound =>
            {
                return Ok(ManifestEffect::WriteFailed);
            }
            Err(error) => return Err(error),
        };
        let Some(parent) = address.parent.as_ref() else {
            return Ok(ManifestEffect::WriteFailed);
        };
        let stat = parent.metadata(&address.leaf)?;
        let mut entries = Vec::new();
        if let Some(stat) = &stat {
            let node = self.owned(&address.path, stat)?;
            if node.kind != MemberKind::File {
                return Ok(ManifestEffect::WriteFailed);
            }
            match parent.regular(&address.leaf, false) {
                Ok(file) => {
                    let metadata = file.metadata()?;
                    if (metadata.dev(), metadata.ino()) != (node.device, node.inode) {
                        return Err(refused());
                    }
                    entries = crate::runs::trial::artifact::manifest::existing(file);
                }
                Err(error) if error.raw_os_error().is_some() => {}
                Err(error) => return Err(error),
            }
        }
        entries.try_reserve(new.len()).map_err(io::Error::other)?;
        entries.extend_from_slice(new);
        if entries.is_empty() {
            return Ok(ManifestEffect::Empty);
        }
        let file = if let Some(stat) = stat {
            let file = match parent.regular(&address.leaf, true) {
                Ok(file) => file,
                Err(error) if error.raw_os_error().is_some() => {
                    return Ok(ManifestEffect::WriteFailed);
                }
                Err(error) => return Err(error),
            };
            let metadata = file.metadata()?;
            if metadata.dev() != stat.st_dev as u64 || metadata.ino() != stat.st_ino as u64 {
                return Err(refused());
            }
            file
        } else {
            let file = match parent.create_file_mode(&address.leaf, 0o666) {
                Ok(file) => file,
                Err(error) if error.raw_os_error().is_some() => {
                    return Ok(ManifestEffect::WriteFailed);
                }
                Err(error) => return Err(error),
            };
            self.remember(&address, None, None)?;
            file
        };
        let mut file = file;
        if file
            .set_len(0)
            .and_then(|_| {
                let mut output = io::BufWriter::with_capacity(CHUNK, &mut file);
                crate::runs::trial::artifact::manifest::write(&mut output, &entries)?;
                output.flush()
            })
            .is_err()
        {
            return Ok(ManifestEffect::WriteFailed);
        }
        if file.sync_all().is_err() {
            return Ok(ManifestEffect::WriteFailed);
        }
        Ok(ManifestEffect::Written)
    }
    pub(crate) fn write_inventory(&self, ordinal: usize, value: &Value) -> io::Result<()> {
        self.inventories
            .json(OsStr::new(&format!("{ordinal:06}.json")), value)
    }
    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    fn remember(
        &mut self,
        address: &Address,
        source: Option<&str>,
        target: Option<Vec<u8>>,
    ) -> io::Result<()> {
        let stat = address
            .parent()?
            .metadata(&address.leaf)?
            .ok_or_else(invalid)?;
        self.nodes.insert(
            address.path.clone(),
            Node {
                device: stat.st_dev as u64,
                inode: stat.st_ino as u64,
                kind: kind(stat.st_mode)?,
                source: source.map(str::to_owned),
                target,
            },
        );
        Ok(())
    }
    fn owned(&self, path: &Path, stat: &libc::stat) -> io::Result<&Node> {
        self.nodes
            .get(path)
            .filter(|node| node.matches(stat))
            .ok_or_else(refused)
    }
    fn directory(&self, path: &Path) -> io::Result<Option<Directory>> {
        let mut current = self.root.clone()?;
        let mut prefix = PathBuf::new();
        for component in path.components() {
            let Component::Normal(component) = component else {
                return Err(refused());
            };
            prefix.push(component);
            let Some(stat) = current.metadata(component)? else {
                return Ok(None);
            };
            let node = self.owned(&prefix, &stat)?;
            if node.kind != MemberKind::Dir {
                return Err(refused());
            }
            let next = current.child(component)?;
            let metadata = next.0.metadata()?;
            if metadata.dev() != node.device || metadata.ino() != node.inode {
                return Err(refused());
            }
            current = next;
        }
        Ok(Some(current))
    }
    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    fn resolve(
        &mut self,
        path: &Path,
        follow_leaf: bool,
        create_parents: bool,
        allow_missing: bool,
        boundary: &Path,
        implicit_mode: u32,
    ) -> io::Result<Address> {
        let mut queue: VecDeque<_> = path
            .components()
            .map(|part| part.as_os_str().to_owned())
            .collect();
        let mut current = Some(self.root.clone()?);
        let mut prefix = PathBuf::new();
        let mut links = 0;
        while let Some(part) = queue.pop_front() {
            if part == "." || part.is_empty() {
                continue;
            }
            if part == ".." {
                if !prefix.pop() {
                    return Err(host_authority_boundary());
                }
                current = self.directory(&prefix)?;
                continue;
            }
            if Path::new(&part).is_absolute() {
                return Err(refused());
            }
            let mut next_path = prefix.clone();
            next_path.push(&part);
            let stat = current
                .as_ref()
                .map(|directory| directory.metadata(&part))
                .transpose()?
                .flatten();
            if let Some(stat) = stat {
                let node = self.owned(&next_path, &stat)?;
                if node.kind == MemberKind::Symlink && (follow_leaf || !queue.is_empty()) {
                    links += 1;
                    if links > 40 {
                        return Err(io::Error::from_raw_os_error(libc::ELOOP));
                    }
                    let target = node.target.as_ref().ok_or_else(invalid)?;
                    let target = Path::new(OsStr::from_bytes(target));
                    let target = if target.is_absolute() {
                        let relative = target
                            .strip_prefix(&self.host_root)
                            .map_err(|_| host_authority_boundary())?;
                        prefix.clear();
                        current = Some(self.root.clone()?);
                        relative
                    } else {
                        target
                    };
                    let mut replacement: VecDeque<_> = target
                        .components()
                        .map(|part| part.as_os_str().to_owned())
                        .collect();
                    replacement.append(&mut queue);
                    queue = replacement;
                    continue;
                }
            }
            if queue.is_empty() {
                if !next_path.starts_with(boundary) {
                    return Err(refused());
                }
                if stat.is_none() && !allow_missing {
                    return Err(io::Error::from(io::ErrorKind::NotFound));
                }
                return Ok(Address {
                    parent: current,
                    leaf: part,
                    path: next_path,
                });
            }
            if let Some(stat) = stat {
                if kind(stat.st_mode)? != MemberKind::Dir {
                    return Err(io::Error::from_raw_os_error(libc::ENOTDIR));
                }
                let directory = current.as_ref().ok_or_else(invalid)?.child(&part)?;
                let metadata = directory.0.metadata()?;
                if metadata.dev() != stat.st_dev as u64 || metadata.ino() != stat.st_ino as u64 {
                    return Err(refused());
                }
                current = Some(directory);
            } else if create_parents {
                validate_relative(&next_path)?;
                let parent = current.as_ref().ok_or_else(invalid)?;
                let child = parent.mkdir(&part, implicit_mode)?;
                let address = Address {
                    parent: Some(parent.clone()?),
                    leaf: part.clone(),
                    path: next_path.clone(),
                };
                self.remember(&address, None, None)?;
                current = Some(child);
            } else if allow_missing {
                current = None;
            } else {
                return Err(io::Error::from(io::ErrorKind::NotFound));
            }
            prefix = next_path;
        }
        if !prefix.starts_with(boundary) {
            return Err(refused());
        }
        let (parent, leaf) = match prefix.file_name() {
            Some(leaf) => (
                self.directory(prefix.parent().unwrap_or_else(|| Path::new("")))?,
                leaf.to_owned(),
            ),
            None => (Some(self.root.clone()?), OsString::from(".")),
        };
        Ok(Address {
            parent,
            leaf,
            path: prefix,
        })
    }
    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    fn ensure_directory(&mut self, address: &Address, mode: u32) -> io::Result<Directory> {
        validate_relative(&address.path)?;
        if address.path.as_os_str().is_empty() {
            return self.root.clone();
        }
        match address.parent()?.metadata(&address.leaf)? {
            Some(stat) => {
                if self.owned(&address.path, &stat)?.kind != MemberKind::Dir {
                    return Err(io::Error::from_raw_os_error(libc::ENOTDIR));
                }
                let directory = address.parent()?.child(&address.leaf)?;
                let metadata = directory.0.metadata()?;
                if metadata.dev() != stat.st_dev as u64 || metadata.ino() != stat.st_ino as u64 {
                    return Err(refused());
                }
                Ok(directory)
            }
            None => {
                let directory = address.parent()?.mkdir(&address.leaf, mode)?;
                self.remember(address, None, None)?;
                Ok(directory)
            }
        }
    }
    fn remove_leaf(&mut self, address: &Address, source: &str) -> io::Result<()> {
        validate_relative(&address.path)?;
        if let Some(stat) = address.parent()?.metadata(&address.leaf)? {
            let node = self.owned(&address.path, &stat)?;
            if node.kind == MemberKind::Dir {
                return Err(io::Error::from_raw_os_error(libc::EISDIR));
            }
            if node.source.as_deref() != Some(source) && node.source.is_some() {
                return Err(refused());
            }
            address.parent()?.unlink(&address.leaf)?;
            self.nodes.remove(&address.path);
        }
        Ok(())
    }
    fn quarantine(
        &self,
        payload: &ArtifactPayload,
        member: ArtifactMember,
    ) -> io::Result<Temporary> {
        self.quarantine_with(payload, member, Directory::clone)
    }
    /// `clone_parent` supplies the cleanup guard's own parent descriptor. It runs
    /// before the staged file exists: a failure (for example `EMFILE`) must leave
    /// nothing behind, because no `Temporary` guard exists yet to unlink it.
    fn quarantine_with(
        &self,
        payload: &ArtifactPayload,
        member: ArtifactMember,
        clone_parent: impl FnOnce(&Directory) -> io::Result<Directory>,
    ) -> io::Result<Temporary> {
        let parent = clone_parent(&self.root)?;
        let (leaf, file) =
            aiperf_core::fsio::staging_name::create_staged("aiperf-artifact", |leaf| {
                self.root.create_file(OsStr::new(leaf))
            })?;
        let mut temporary = Temporary {
            parent,
            file,
            leaf: OsString::from(leaf),
        };
        let mut source = payload.reader()?;
        source.seek(SeekFrom::Start(member.offset))?;
        let mut remaining = member.length;
        let mut hash = Sha256::new();
        let mut bytes = [0; CHUNK];
        while remaining > 0 {
            crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
            let count = remaining.min(bytes.len() as u64) as usize;
            source.read_exact(&mut bytes[..count])?;
            hash.update(&bytes[..count]);
            sparse_write(&mut temporary.file, &bytes[..count])?;
            remaining -= count as u64;
        }
        temporary.file.set_len(member.length)?;
        if <[u8; 32]>::from(hash.finalize()) != member.sha256 {
            return Err(invalid());
        }
        temporary.file.sync_all()?;
        Ok(temporary)
    }
    fn file(
        &mut self,
        address: &Address,
        source: &str,
        temporary: &mut Temporary,
        member: ArtifactMember,
        policy: Policy,
    ) -> io::Result<()> {
        validate_relative(&address.path)?;
        let mode = effective_mode(member.mode, policy);
        if policy == Policy::Data
            && let Some(stat) = address.parent()?.metadata(&address.leaf)?
        {
            let node = self.owned(&address.path, &stat)?;
            if node.kind != MemberKind::File
                || (node.source.as_deref() != Some(source) && node.source.is_some())
            {
                return Err(refused());
            }
            let mut file = address.parent()?.regular(&address.leaf, true)?;
            if file.metadata()?.ino() != node.inode || file.metadata()?.dev() != node.device {
                return Err(refused());
            }
            file.set_len(0)?;
            temporary.file.seek(SeekFrom::Start(0))?;
            copy_sparse(&mut temporary.file, &mut file, member.length)?;
            set_mode(&file, mode)?;
            file.sync_all()?;
            return Ok(());
        }
        set_mode(&temporary.file, mode)?;
        self.remove_leaf(address, source)?;
        temporary
            .parent
            .link(&temporary.leaf, address.parent()?, &address.leaf)?;
        self.remember(address, Some(source), None)
    }
    fn symbolic(&mut self, address: &Address, source: &str, target: Vec<u8>) -> io::Result<()> {
        self.remove_leaf(address, source)?;
        address.parent()?.symlink(&address.leaf, &target)?;
        self.remember(address, Some(source), Some(target))
    }
    fn hardlink(&mut self, address: &Address, source: &str, reference: &Address) -> io::Result<()> {
        let stat = reference
            .parent()?
            .metadata(&reference.leaf)?
            .ok_or_else(invalid)?;
        let node = self.owned(&reference.path, &stat)?;
        if node.kind == MemberKind::Dir || node.source.as_deref() != Some(source) {
            return Err(refused());
        }
        let target = node.target.clone();
        self.remove_leaf(address, source)?;
        reference
            .parent()?
            .link(&reference.leaf, address.parent()?, &address.leaf)?;
        self.remember(address, Some(source), target)
    }
    fn link_mode(&mut self, address: &Address, boundary: &Path, mode: u32) -> io::Result<()> {
        let resolved = self.resolve(&address.path, true, false, false, boundary, 0o777)?;
        validate_relative(&resolved.path)?;
        if resolved.path.as_os_str().is_empty() {
            return Err(refused());
        }
        let stat = resolved
            .parent()?
            .metadata(&resolved.leaf)?
            .ok_or_else(invalid)?;
        let node = self.owned(&resolved.path, &stat)?;
        if node.kind == MemberKind::Dir {
            let directory = resolved.parent()?.child(&resolved.leaf)?;
            let metadata = directory.0.metadata()?;
            if metadata.dev() != node.device || metadata.ino() != node.inode {
                return Err(refused());
            }
            directory.mode(mode)
        } else {
            let file = resolved.parent()?.regular(&resolved.leaf, false)?;
            if file.metadata()?.dev() != node.device || file.metadata()?.ino() != node.inode {
                return Err(refused());
            }
            set_mode(&file, mode)
        }
    }
    pub(crate) fn prepare_failed_collection(
        &mut self,
        target: &Path,
        kind: crate::runs::trial::ArtifactKind,
    ) -> io::Result<()> {
        validate_relative(target)?;
        let directory = if kind.is_directory() {
            target
        } else {
            target.parent().unwrap_or_else(|| Path::new(""))
        };
        let address = self.resolve(directory, true, true, true, Path::new(""), 0o755)?;
        self.ensure_directory(&address, 0o755)?;
        Ok(())
    }

    /// Serialize final owned inodes, not acquisition history or ambient host paths.
    /// Link resolution is explicit and contained; file/link reads remain no-follow.
    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    pub(crate) fn write_final_archive(
        &mut self,
        target: &Path,
        archive_root: &Path,
        output: impl Write,
    ) -> io::Result<Option<bool>> {
        validate_relative(target)?;
        validate_relative(archive_root)?;
        let present = match self.resolve(target, true, false, false, Path::new(""), 0o755) {
            Ok(address) => address,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) || error.raw_os_error() == Some(libc::ELOOP) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let present_stat = present
            .parent()?
            .metadata(&present.leaf)?
            .ok_or_else(invalid)?;
        let is_directory = kind(present_stat.st_mode)? == MemberKind::Dir;
        // Harbor uploads selected directory links as their contained contents.
        // Selected file links are retained as links rather than opened as files.
        let selected = if is_directory {
            present.path
        } else {
            self.resolve(target, false, false, false, Path::new(""), 0o755)?
                .path
        };
        let mut paths = Vec::new();
        paths
            .try_reserve(self.nodes.len().saturating_add(1))
            .map_err(io::Error::other)?;
        paths.push(selected.clone());
        if is_directory {
            paths.extend(
                self.nodes
                    .keys()
                    .filter(|path| **path != selected && path.starts_with(&selected))
                    .cloned(),
            );
        }
        let mut builder = tar::Builder::new(output);
        let mut aliases = BTreeMap::new();
        for path in paths {
            crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
            let address = self.resolve(&path, false, false, false, Path::new(""), 0o755)?;
            let stat = address
                .parent()?
                .metadata(&address.leaf)?
                .ok_or_else(invalid)?;
            let member_kind = kind(stat.st_mode)?;
            let node = if path.as_os_str().is_empty() {
                None
            } else {
                Some(self.owned(&path, &stat)?)
            };
            let relative = path.strip_prefix(&selected).map_err(|_| invalid())?;
            let placed = if relative.as_os_str().is_empty() {
                archive_root.to_owned()
            } else {
                archive_root.join(relative)
            };
            let name = if placed.as_os_str().is_empty() {
                Path::new(".")
            } else {
                placed.as_path()
            };
            let mut header = tar::Header::new_gnu();
            let mode = if relative.as_os_str().is_empty() && is_directory {
                0o777
            } else {
                self.directory_modes
                    .get(&path)
                    .copied()
                    .unwrap_or(stat.st_mode as u32 & 0o7777)
            };
            header.set_mode(mode);
            header.set_uid(0);
            header.set_gid(0);
            // Serialize the final owned inode AFTER route-specific acquisition.
            // Normal Harbor COPY upload first produces whole-second headers,
            // then the receiving extractor applies its epoch/range clamp.
            let modified = crate::runs::trial::artifact::payload::mtime::copy::produced(
                crate::runs::trial::artifact::payload::mtime::Timestamp {
                    seconds: stat.st_mtime,
                    nanoseconds: u32::try_from(stat.st_mtime_nsec).map_err(|_| invalid())?,
                },
            );
            header.set_mtime(modified.seconds as u64);
            mtime::append_timestamp(&mut builder, modified)?;
            let identity = (stat.st_dev as u64, stat.st_ino as u64);
            if member_kind != MemberKind::Dir
                && let Some(previous) = aliases.get(&identity)
            {
                header.set_entry_type(tar::EntryType::Link);
                header.set_size(0);
                builder.append_link(&mut header, name, previous)?;
                continue;
            }
            match member_kind {
                MemberKind::Dir => {
                    header.set_entry_type(tar::EntryType::Directory);
                    header.set_size(0);
                    header.set_cksum();
                    builder.append_data(&mut header, name, io::empty())?;
                }
                MemberKind::Symlink => {
                    let target = node
                        .and_then(|node| node.target.as_ref())
                        .ok_or_else(invalid)?;
                    header.set_entry_type(tar::EntryType::Symlink);
                    header.set_size(0);
                    // append_link canonicalizes Path components, which would
                    // silently rewrite raw symlink data such as './real//'.
                    if target.len() > 100 {
                        let mut extension = tar::Header::new_gnu();
                        extension.set_path("././@LongLink")?;
                        extension.set_entry_type(tar::EntryType::new(b'K'));
                        extension.set_mode(0o600);
                        extension
                            .set_size((target.len() as u64).checked_add(1).ok_or_else(invalid)?);
                        extension.set_cksum();
                        builder
                            .append(&extension, target.as_slice().chain(io::Cursor::new([0])))?;
                    }
                    header.set_link_name_literal(&target[..target.len().min(100)])?;
                    header.set_cksum();
                    builder.append_data(&mut header, name, io::empty())?;
                    aliases.insert(identity, name.to_owned());
                }
                MemberKind::File => {
                    let file = address.parent()?.regular(&address.leaf, false)?;
                    let metadata = file.metadata()?;
                    if metadata.dev() != identity.0 || metadata.ino() != identity.1 {
                        return Err(refused());
                    }
                    header.set_entry_type(tar::EntryType::Regular);
                    header.set_size(metadata.len());
                    header.set_cksum();
                    builder.append_data(&mut header, name, CheckpointReader(file))?;
                    aliases.insert(identity, name.to_owned());
                }
            }
        }
        builder.finish()?;
        Ok(Some(is_directory))
    }

    pub(crate) fn materialize(
        &mut self,
        artifact: &CollectedArtifact,
        destination: &Path,
    ) -> io::Result<Vec<Value>> {
        let ArtifactOutcome::Collected { payload } = &artifact.outcome else {
            return Err(invalid());
        };
        if payload.reader()?.length()? != payload.length()? {
            return Err(invalid());
        }
        let policy = if payload.is_directory() && !artifact.declaration.exclude().is_empty() {
            Policy::Data
        } else {
            Policy::Copy
        };
        let implicit_mode = if policy == Policy::Data { 0o777 } else { 0o755 };
        validate_relative(destination)?;
        let mut base = self.resolve(destination, true, true, true, Path::new(""), implicit_mode)?;
        validate_relative(&base.path)?;
        let scope = if payload.is_directory() {
            self.ensure_directory(&base, 0o777)?;
            base.path.clone()
        } else {
            if base
                .parent()?
                .metadata(&base.leaf)?
                .is_some_and(|stat| kind(stat.st_mode).ok() == Some(MemberKind::Dir))
            {
                let basename = Path::new(artifact.declaration.source())
                    .file_name()
                    .ok_or_else(invalid)?;
                let placed = base.path.join(basename);
                base = self.resolve(&placed, true, true, true, Path::new(""), implicit_mode)?;
            }
            base.path
                .parent()
                .unwrap_or_else(|| Path::new(""))
                .to_path_buf()
        };
        let mut directories = Vec::new();
        let mut inventory = Vec::new();
        inventory
            .try_reserve_exact(payload.len())
            .map_err(io::Error::other)?;
        for ordinal in 0..payload.len() {
            crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
            let member = payload.member(ordinal).ok_or_else(invalid)?;
            // Go's tar reader parses timestamps before exposing a member body.
            let copy_time = if policy == Policy::Copy {
                Some(
                    payload
                        .docker_copy_timestamp(ordinal)
                        .map_err(io::Error::other)?,
                )
            } else {
                None
            };
            let relative = payload.path(ordinal)?;
            validate_relative(&relative)?;
            let path = base.path.join(&relative);
            let mut address =
                self.resolve(&path, false, true, true, Path::new(""), implicit_mode)?;
            if policy == Policy::Data {
                let real = self.resolve(&path, true, false, true, &scope, implicit_mode)?;
                if matches!(member.kind, MemberKind::File | MemberKind::Dir)
                    && payload.hardlink_target(ordinal)?.is_none()
                {
                    address = real;
                }
            }
            validate_relative(&address.path)?;
            let hardlink = payload.hardlink_target(ordinal)?;
            let is_hardlink = hardlink.is_some();
            let mut sets_data_time =
                policy == Policy::Data && member.kind == MemberKind::File && hardlink.is_none();
            let mut temporary = if member.kind == MemberKind::File && hardlink.is_none() {
                Some(self.quarantine(payload, member)?)
            } else {
                if member.kind != MemberKind::Dir {
                    verify_member(payload, member)?;
                }
                None
            };
            let mut actual_link = None;
            if let Some(target) = hardlink {
                let target = Path::new(OsStr::from_bytes(&target));
                validate_relative(target)?;
                let reference_path = base.path.join(target);
                let reference = self.resolve(
                    &reference_path,
                    false,
                    false,
                    false,
                    Path::new(""),
                    implicit_mode,
                )?;
                let mut fallback_link = None;
                if policy == Policy::Data {
                    let resolved =
                        self.resolve(&reference_path, true, false, true, &scope, implicit_mode)?;
                    let exists = resolved
                        .parent
                        .as_ref()
                        .map(|parent| parent.metadata(&resolved.leaf))
                        .transpose()?
                        .flatten()
                        .is_some();
                    if !exists {
                        // Python's makelink falls back to extracting the original
                        // symlink member when exists(link_target) is false. This
                        // creates a fresh symlink inode rather than a hardlink.
                        fallback_link = self
                            .nodes
                            .get(&reference.path)
                            .and_then(|node| node.target.clone());
                    }
                }
                if let Some(target) = fallback_link {
                    self.symbolic(&address, artifact.declaration.source(), target)?;
                } else {
                    self.hardlink(&address, artifact.declaration.source(), &reference)?;
                }
                if policy == Policy::Data {
                    match self.link_mode(&address, &scope, effective_mode(member.mode, policy)) {
                        // The dangling fallback's chmod raises ExtractError,
                        // which Python's default errorlevel=1 treats as nonfatal.
                        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                        Ok(()) => sets_data_time = true,
                        Err(error) => return Err(error),
                    }
                } else {
                    self.copy_hardlink_mode(&address, member.mode)?;
                }
                actual_link = self
                    .nodes
                    .get(&address.path)
                    .and_then(|node| node.target.clone());
            } else {
                match member.kind {
                    MemberKind::Dir => {
                        self.ensure_directory(&address, 0o777)?;
                        if policy == Policy::Data {
                            directories.try_reserve(1).map_err(io::Error::other)?;
                            directories.push((
                                mtime::directory_order(&payload.raw_path(ordinal)?)?,
                                address.path.clone(),
                                ordinal,
                            ));
                        }
                        if policy == Policy::Copy && !relative.as_os_str().is_empty() {
                            directories.try_reserve(1).map_err(io::Error::other)?;
                            directories.push((Vec::new(), address.path.clone(), ordinal));
                            self.directory_modes
                                .insert(address.path.clone(), member.mode & 0o7777);
                        }
                    }
                    MemberKind::File => self.file(
                        &address,
                        artifact.declaration.source(),
                        temporary.as_mut().ok_or_else(invalid)?,
                        member,
                        policy,
                    )?,
                    MemberKind::Symlink => {
                        let raw = payload.link_target(ordinal)?.ok_or_else(invalid)?;
                        if raw.len() as u64 != member.length
                            || <[u8; 32]>::from(Sha256::digest(&raw)) != member.sha256
                        {
                            return Err(invalid());
                        }
                        let target = if policy == Policy::Data {
                            if Path::new(OsStr::from_bytes(&raw)).is_absolute() {
                                return Err(refused());
                            }
                            let candidate = address
                                .path
                                .parent()
                                .unwrap_or_else(|| Path::new(""))
                                .join(OsStr::from_bytes(&raw));
                            self.resolve(&candidate, true, false, true, &scope, implicit_mode)?;
                            normalize_link(&raw)?
                        } else {
                            // The deployed Docker 29.8.1 copy route preserves
                            // escaping relative and absolute targets as raw link
                            // data. Retention grants no traversal authority: any
                            // later lookup still uses the owned-component resolver.
                            raw
                        };
                        self.symbolic(&address, artifact.declaration.source(), target.clone())?;
                        actual_link = Some(target);
                    }
                }
            }
            if sets_data_time {
                // Conversion happens after extraction/chmod, preserving the
                // written prefix when Python would raise ValueError/OverflowError.
                let time = payload.data_timestamp(ordinal).map_err(io::Error::other)?;
                mtime::tolerate_utime(self.timestamp(&address.path, &scope, time))?;
            }
            if let Some(time) = copy_time
                && member.kind != MemberKind::Dir
                && !(is_hardlink && member.kind == MemberKind::Symlink)
            {
                self.copy_time(&address, time)?;
            }
            inventory.push(serde_json::json!({
                "path": relative.to_str(), "raw_path_bytes": payload.raw_path(ordinal)?,
                "link_target_bytes": payload.link_target(ordinal)?, "materialized_link_target_bytes": actual_link,
                "hardlink_target_bytes": payload.hardlink_target(ordinal)?,
                "kind": match member.kind { MemberKind::File => "file", MemberKind::Dir => "directory", MemberKind::Symlink => "symlink" },
                "mode": member.mode, "length": member.length,
                "sha256": member.sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                "storage": "filesystem", "destination": address.path.to_str().map(|path| format!("artifacts/{path}")),
            }));
        }
        if policy == Policy::Data {
            directories.sort_by(|left, right| right.0.cmp(&left.0));
        }
        for (_, path, ordinal) in directories {
            crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
            if policy == Policy::Data {
                self.deferred_directory_timestamp(&path, &scope, payload, ordinal)?;
            } else {
                let address =
                    self.resolve(&path, false, false, false, Path::new(""), implicit_mode)?;
                self.copy_time(
                    &address,
                    payload
                        .docker_copy_timestamp(ordinal)
                        .map_err(io::Error::other)?,
                )?;
            }
        }
        Ok(inventory)
    }
}

struct CheckpointReader(File);
impl Read for CheckpointReader {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
        let count = output.len().min(CHUNK);
        self.0.read(&mut output[..count])
    }
}

struct Temporary {
    parent: Directory,
    file: File,
    leaf: OsString,
}
impl Drop for Temporary {
    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    fn drop(&mut self) {
        if let (Ok(Some(stat)), Ok(metadata)) =
            (self.parent.metadata(&self.leaf), self.file.metadata())
            && stat.st_dev as u64 == metadata.dev()
            && stat.st_ino as u64 == metadata.ino()
        {
            let _ = self.parent.unlink(&self.leaf);
        }
    }
}
fn verify_member(payload: &ArtifactPayload, member: ArtifactMember) -> io::Result<()> {
    let mut source = payload.reader()?;
    source.seek(SeekFrom::Start(member.offset))?;
    let mut remaining = member.length;
    let mut hash = Sha256::new();
    let mut bytes = [0; CHUNK];
    while remaining > 0 {
        crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
        let count = remaining.min(bytes.len() as u64) as usize;
        source.read_exact(&mut bytes[..count])?;
        hash.update(&bytes[..count]);
        remaining -= count as u64;
    }
    if <[u8; 32]>::from(hash.finalize()) != member.sha256 {
        return Err(invalid());
    }
    Ok(())
}
fn set_mode(file: &File, mode: u32) -> io::Result<()> {
    // SAFETY: fchmod acts on an already-open regular inode, never a link path.
    syscall(unsafe { libc::fchmod(file.as_raw_fd(), mode as libc::mode_t) })
}
fn effective_mode(mode: u32, policy: Policy) -> u32 {
    if policy == Policy::Copy {
        return mode & 0o7777;
    }
    let mut mode = mode & 0o755;
    if mode & 0o100 == 0 {
        mode &= !0o111;
    }
    mode | 0o600
}
fn sparse_write(file: &mut File, bytes: &[u8]) -> io::Result<()> {
    if bytes.iter().all(|byte| *byte == 0) {
        file.seek(SeekFrom::Current(bytes.len() as i64))?;
        Ok(())
    } else {
        file.write_all(bytes)
    }
}
fn copy_sparse(source: &mut File, destination: &mut File, length: u64) -> io::Result<()> {
    let mut remaining = length;
    let mut bytes = [0; CHUNK];
    while remaining > 0 {
        crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
        let count = remaining.min(bytes.len() as u64) as usize;
        source.read_exact(&mut bytes[..count])?;
        sparse_write(destination, &bytes[..count])?;
        remaining -= count as u64;
    }
    destination.set_len(length)
}
fn validate_relative(path: &Path) -> io::Result<()> {
    if path
        .components()
        .any(|part| !matches!(part, Component::Normal(_) | Component::CurDir))
        || path.as_os_str().as_bytes().contains(&0)
    {
        return Err(refused());
    }
    Ok(())
}
fn normalize_link(bytes: &[u8]) -> io::Result<Vec<u8>> {
    let path = Path::new(OsStr::from_bytes(bytes));
    let mut parts: Vec<&OsStr> = Vec::new();
    for part in path.components() {
        match part {
            Component::Normal(part) => parts.push(part),
            Component::ParentDir => {
                if parts.last().is_some_and(|part| *part != "..") {
                    parts.pop();
                } else {
                    parts.push(OsStr::new(".."));
                }
            }
            Component::CurDir => {}
            _ => return Err(refused()),
        }
    }
    let mut result = Vec::new();
    for part in parts {
        if !result.is_empty() {
            result.push(b'/');
        }
        result.extend_from_slice(part.as_bytes());
    }
    if result.is_empty() {
        result.push(b'.');
    }
    Ok(result)
}

#[cfg(test)]
mod quarantine_tests {
    use super::*;
    use crate::runs::trial::artifact::tree::tests::artifact;

    fn tree_and_payload(trial: &Path) -> (Tree, std::sync::Arc<ArtifactPayload>, ArtifactMember) {
        let tree = Tree::create(trial, TreeKind::Declared).unwrap();
        let capture = artifact(
            &[(b"member", b'0', 0o644, b"quarantined")],
            false,
            false,
            "/m",
        );
        let ArtifactOutcome::Collected { payload } = capture.outcome else {
            panic!("the fixture collects its payload");
        };
        let member = payload.member(0).unwrap();
        (tree, payload, member)
    }

    fn staged_names(trial: &Path) -> Vec<String> {
        std::fs::read_dir(trial.join("artifacts"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect()
    }

    #[test]
    fn a_failed_parent_clone_leaves_no_staged_quarantine_file() {
        let trial = tempfile::tempdir().unwrap();
        let (tree, payload, member) = tree_and_payload(trial.path());
        let error = tree
            .quarantine_with(&payload, member, |_| {
                Err(io::Error::from_raw_os_error(libc::EMFILE))
            })
            .err()
            .expect("the injected clone failure is surfaced");
        assert_eq!(error.raw_os_error(), Some(libc::EMFILE));
        assert_eq!(staged_names(trial.path()), Vec::<String>::new());
    }

    #[test]
    fn a_quarantined_file_is_staged_then_removed_by_its_guard() {
        let trial = tempfile::tempdir().unwrap();
        let (tree, payload, member) = tree_and_payload(trial.path());
        let temporary = tree.quarantine(&payload, member).unwrap();
        let staged = staged_names(trial.path());
        assert_eq!(staged.len(), 1);
        assert!(staged[0].starts_with(".aiperf-artifact."), "{staged:?}");
        drop(temporary);
        assert_eq!(staged_names(trial.path()), Vec::<String>::new());
    }
}
