// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Private final-view ingress. This consumes only the controller's normalized
//! GNU tar, never task archive history, and never expands an archive on the host.

use super::*;
use std::path::{Component, PathBuf};

#[path = "artifact_restore/mtime.rs"]
mod mtime;
use mtime::Modified;

const BLOCK: usize = 512;
const CHUNK: usize = 64 * 1024;

struct Member {
    path: PathBuf,
    link: Option<Vec<u8>>,
    kind: u8,
    mode: u32,
    length: u64,
    modified: Modified,
}

struct Archive<R> {
    input: R,
    name: Option<Vec<u8>>,
    link: Option<Vec<u8>>,
    modified: Option<Modified>,
    remaining: u64,
    padding: usize,
}

fn number(bytes: &[u8]) -> io::Result<u64> {
    if bytes.first().is_some_and(|byte| byte & 0x80 != 0) {
        // GNU's positive base-256 representation is used for large files.
        if bytes[0] & 0x40 != 0 {
            return Err(invalid());
        }
        let mut value = (bytes[0] & 0x7f) as u64;
        for byte in &bytes[1..] {
            value = value
                .checked_mul(256)
                .and_then(|value| value.checked_add(*byte as u64))
                .ok_or_else(invalid)?;
        }
        return Ok(value);
    }
    let mut value = 0u64;
    let mut started = false;
    let mut ended = false;
    for byte in bytes {
        match byte {
            b'0'..=b'7' if !ended => {
                started = true;
                value = value
                    .checked_mul(8)
                    .and_then(|value| value.checked_add((byte - b'0') as u64))
                    .ok_or_else(invalid)?;
            }
            b' ' if !started => {}
            0 | b' ' => {
                ended = true;
            }
            _ => return Err(invalid()),
        }
    }
    Ok(value)
}

fn field(bytes: &[u8]) -> io::Result<Vec<u8>> {
    let end = bytes
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(bytes.len());
    if bytes[end..].iter().any(|byte| *byte != 0) {
        return Err(invalid());
    }
    let mut value = Vec::new();
    value.try_reserve_exact(end).map_err(|_| invalid())?;
    value.extend_from_slice(&bytes[..end]);
    Ok(value)
}

fn relative(bytes: &[u8]) -> io::Result<PathBuf> {
    if bytes.contains(&0) || bytes.starts_with(b"/") {
        return Err(invalid());
    }
    let mut result = PathBuf::new();
    for component in Path::new(OsStr::from_bytes(bytes)).components() {
        match component {
            Component::CurDir => {}
            Component::Normal(name) => result.push(name),
            _ => return Err(invalid()),
        }
    }
    Ok(result)
}

#[derive(Debug)]
struct ControlBoundary;
impl std::fmt::Display for ControlBoundary {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        output.write_str("private artifact control boundary refused")
    }
}
impl std::error::Error for ControlBoundary {}
fn control_boundary() -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, ControlBoundary)
}

struct Protection {
    path: PathBuf,
    subtree: bool,
    identity: Option<(u64, u64)>,
}

struct Root {
    file: File,
    protections: Vec<Protection>,
    executable: (u64, u64),
    held_directories: std::cell::Cell<u64>,
}

fn open_raw(dir: &File, child: &OsStr, flags: c_int, mode: u32) -> io::Result<File> {
    let child = CString::new(child.as_bytes()).map_err(|_| invalid())?;
    // SAFETY: one NUL-free component under a retained directory, fresh owned FD.
    let fd = unsafe {
        openat(
            dir.as_raw_fd(),
            child.as_ptr(),
            flags | O_CLOEXEC | O_NOFOLLOW,
            mode,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg_attr(
    test,
    allow(
        dead_code,
        reason = "Partial helper unit-test inclusion omits the standalone dispatcher."
    )
)]
fn absolute(path: &str) -> io::Result<PathBuf> {
    if !path.starts_with('/') {
        return Err(invalid());
    }
    relative(path.trim_start_matches('/').as_bytes())
}

impl Root {
    fn protected(&self, path: &Path) -> bool {
        self.protections.iter().any(|protection| {
            path == protection.path || (protection.subtree && path.starts_with(&protection.path))
        })
    }
    fn ancestor(&self, path: &Path) -> bool {
        self.protections
            .iter()
            .any(|protection| protection.path.starts_with(path))
    }
    fn authority(&self, path: &Path, file: &File) -> io::Result<()> {
        let metadata = file.metadata()?;
        let identity = (metadata.dev(), metadata.ino());
        if self.protected(path)
            || identity == self.executable
            || self
                .protections
                .iter()
                .any(|protection| protection.identity == Some(identity))
        {
            return Err(control_boundary());
        }
        Ok(())
    }
    fn directory(&self, path: &Path, create: bool) -> io::Result<(File, PathBuf)> {
        let mut pending = export_components(path.as_os_str().as_bytes())?;
        let mut stack = vec![(self.file.try_clone()?, PathBuf::new())];
        let mut links = 0usize;
        while let Some(component) = pending.pop_front() {
            match component.as_bytes() {
                b"" | b"." => continue,
                b".." => {
                    if stack.len() > 1 {
                        stack.pop();
                    }
                    continue;
                }
                _ => {}
            }
            let (parent, prefix) = stack.last().ok_or_else(invalid)?;
            let next = prefix.join(&component);
            if self.protected(&next) {
                return Err(control_boundary());
            }
            let anchor = match open_raw(parent, &component, O_PATH, 0) {
                Ok(anchor) => anchor,
                Err(error) if create && error.kind() == io::ErrorKind::NotFound => {
                    let name = CString::new(component.as_bytes()).map_err(|_| invalid())?;
                    // SAFETY: single component below the retained current directory.
                    if unsafe { mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o777) } != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    open_raw(parent, &component, O_PATH, 0)?
                }
                Err(error) => return Err(error),
            };
            self.authority(&next, &anchor)?;
            let metadata = anchor.metadata()?;
            if metadata.is_symlink() {
                links = links.checked_add(1).ok_or_else(invalid)?;
                if links > 40 {
                    return Err(io::Error::from_raw_os_error(40));
                }
                let target = link_target(&anchor)?;
                if target.starts_with(b"/") {
                    stack.truncate(1);
                }
                let mut replacement = export_components(&target)?;
                replacement
                    .try_reserve(pending.len())
                    .map_err(|_| invalid())?;
                replacement.append(&mut pending);
                pending = replacement;
            } else {
                if !metadata.is_dir() {
                    return Err(io::ErrorKind::NotADirectory.into());
                }
                let directory = open_raw(&anchor, OsStr::new("."), O_DIRECTORY, 0)?;
                let actual = directory.metadata()?;
                if (actual.dev(), actual.ino()) != (metadata.dev(), metadata.ino()) {
                    return Err(control_boundary());
                }
                ensure_nofile(self.held_directories.get() + stack.len() as u64 + 65)?;
                stack.try_reserve(1).map_err(|_| invalid())?;
                stack.push((directory, next));
            }
        }
        stack.pop().ok_or_else(invalid)
    }
    fn parent(&self, path: &Path, create: bool) -> io::Result<(File, OsString, PathBuf)> {
        let name = path.file_name().ok_or_else(invalid)?.to_owned();
        let (parent, prefix) =
            self.directory(path.parent().unwrap_or_else(|| Path::new("")), create)?;
        let resolved = prefix.join(&name);
        if self.protected(&resolved) {
            return Err(control_boundary());
        }
        Ok((parent, name, resolved))
    }
}

#[derive(Default, Debug)]
struct Observations {
    omitted: u64,
    cleanup_errors: u64,
    mountpoints: u64,
}

fn unlink_raw(parent: &File, leaf: &OsStr, directory: bool) -> io::Result<()> {
    let name = CString::new(leaf.as_bytes()).map_err(|_| invalid())?;
    // SAFETY: the selected entry itself is removed, never its symlink target.
    if unsafe {
        unlinkat(
            parent.as_raw_fd(),
            name.as_ptr(),
            if directory { AT_REMOVEDIR } else { 0 },
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn cleanup_error(error: io::Error, observations: &mut Observations) -> io::Result<()> {
    if error
        .get_ref()
        .is_some_and(|cause| cause.is::<ControlBoundary>())
    {
        return Err(error);
    }
    observations.cleanup_errors = observations
        .cleanup_errors
        .checked_add(1)
        .ok_or_else(invalid)?;
    if error.raw_os_error() == Some(16) {
        observations.mountpoints = observations
            .mountpoints
            .checked_add(1)
            .ok_or_else(invalid)?;
    }
    Ok(())
}

impl Root {
    fn clear(
        &self,
        directory: &File,
        prefix: &Path,
        observations: &mut Observations,
    ) -> io::Result<()> {
        ensure_nofile(self.held_directories.get() + prefix.components().count() as u64 + 65)?;
        for entry in fs::read_dir(format!("/proc/self/fd/{}", directory.as_raw_fd()))? {
            let entry = entry?;
            let name = entry.file_name();
            let path = prefix.join(&name);
            if self.protected(&path) {
                observations.omitted = observations.omitted.checked_add(1).ok_or_else(invalid)?;
                continue;
            }
            let anchor = match open_raw(directory, &name, O_PATH, 0) {
                Ok(anchor) => anchor,
                Err(error) => {
                    cleanup_error(error, observations)?;
                    continue;
                }
            };
            self.authority(&path, &anchor)?;
            let metadata = anchor.metadata()?;
            if metadata.is_dir() {
                let nested = open_raw(&anchor, OsStr::new("."), O_DIRECTORY, 0)?;
                if let Err(error) = self.clear(&nested, &path, observations) {
                    cleanup_error(error, observations)?;
                }
            }
            if self.ancestor(&path) {
                continue;
            }
            let current = open_raw(directory, &name, O_PATH, 0)?;
            let current = current.metadata()?;
            if (current.dev(), current.ino()) != (metadata.dev(), metadata.ino()) {
                return Err(control_boundary());
            }
            if let Err(error) = unlink_raw(directory, &name, metadata.is_dir()) {
                cleanup_error(error, observations)?;
            }
        }
        Ok(())
    }
}

struct RawTemporary {
    parent: File,
    name: OsString,
    file: File,
    published: bool,
}
impl RawTemporary {
    fn new(parent: &File) -> io::Result<Self> {
        loop {
            let name = OsString::from(format!(
                ".aiperf-transfer-{}-{}",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            ));
            match open_raw(parent, &name, O_WRONLY | O_CREAT | O_EXCL, 0o600) {
                Ok(file) => {
                    return Ok(Self {
                        parent: parent.try_clone()?,
                        name,
                        file,
                        published: false,
                    });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
    }
    fn publish(&mut self, target: &OsStr) -> io::Result<()> {
        let source = CString::new(self.name.as_bytes()).map_err(|_| invalid())?;
        let target = CString::new(target.as_bytes()).map_err(|_| invalid())?;
        // SAFETY: both checked names are below the same retained directory.
        if unsafe {
            renameat(
                self.parent.as_raw_fd(),
                source.as_ptr(),
                self.parent.as_raw_fd(),
                target.as_ptr(),
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        self.published = true;
        Ok(())
    }
}
impl Drop for RawTemporary {
    fn drop(&mut self) {
        if !self.published
            && let (Ok(actual), Ok(expected)) = (
                open_raw(&self.parent, &self.name, O_PATH, 0).and_then(|file| file.metadata()),
                self.file.metadata(),
            )
            && (actual.dev(), actual.ino()) == (expected.dev(), expected.ino())
        {
            let _ = unlink_raw(&self.parent, &self.name, false);
        }
    }
}

struct Written {
    path: PathBuf,
    identity: (u64, u64),
    is_directory: bool,
}

impl Root {
    fn leaf(&self, path: &Path) -> io::Result<Option<(File, File, OsString, PathBuf)>> {
        let (parent, name, resolved) = self.parent(path, true)?;
        match open_raw(&parent, &name, O_PATH, 0) {
            Ok(anchor) => {
                self.authority(&resolved, &anchor)?;
                Ok(Some((anchor, parent, name, resolved)))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }
    fn prepare_directory(
        &self,
        path: &Path,
        observations: &mut Observations,
    ) -> io::Result<(File, PathBuf)> {
        if path.as_os_str().is_empty() {
            return Ok((self.file.try_clone()?, PathBuf::new()));
        }
        let (parent, name, resolved) = self.parent(path, true)?;
        let directory = match open_raw(&parent, &name, O_PATH, 0) {
            Ok(anchor) => {
                self.authority(&resolved, &anchor)?;
                if anchor.metadata()?.is_dir() {
                    open_raw(&anchor, OsStr::new("."), O_DIRECTORY, 0)?
                } else {
                    unlink_raw(&parent, &name, false)?;
                    self.mkdir(&parent, &name)?
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => self.mkdir(&parent, &name)?,
            Err(error) => return Err(error),
        };
        if self.ancestor(&resolved) {
            observations.omitted = observations.omitted.checked_add(1).ok_or_else(invalid)?;
        }
        Ok((directory, resolved))
    }
    fn mkdir(&self, parent: &File, name: &OsStr) -> io::Result<File> {
        let value = CString::new(name.as_bytes()).map_err(|_| invalid())?;
        // SAFETY: one checked component below the retained directory.
        if unsafe { mkdirat(parent.as_raw_fd(), value.as_ptr(), 0o777) } != 0 {
            return Err(io::Error::last_os_error());
        }
        open_raw(parent, name, O_DIRECTORY, 0)
    }
    fn remove_existing(
        &self,
        parent: &File,
        name: &OsStr,
        path: &Path,
        observations: &mut Observations,
    ) -> io::Result<()> {
        let anchor = match open_raw(parent, name, O_PATH, 0) {
            Ok(anchor) => anchor,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        self.authority(path, &anchor)?;
        if self.ancestor(path) {
            return Err(control_boundary());
        }
        let metadata = anchor.metadata()?;
        if metadata.is_dir() {
            let directory = open_raw(&anchor, OsStr::new("."), O_DIRECTORY, 0)?;
            self.clear(&directory, path, observations)?;
        }
        let current = open_raw(parent, name, O_PATH, 0)?.metadata()?;
        if (current.dev(), current.ino()) != (metadata.dev(), metadata.ino()) {
            return Err(control_boundary());
        }
        unlink_raw(parent, name, metadata.is_dir())
    }
    fn file_target(&self, target: &Path, basename: &OsStr) -> io::Result<PathBuf> {
        let mut target = target.to_owned();
        for _ in 0..=40 {
            if target.file_name().is_none() {
                let (_, resolved) = self.directory(&target, false)?;
                return Ok(resolved.join(basename));
            }
            let Some((anchor, _, _, resolved)) = self.leaf(&target)? else {
                return Ok(target);
            };
            let metadata = anchor.metadata()?;
            if metadata.is_symlink() {
                let link = link_target(&anchor)?;
                target = if link.starts_with(b"/") {
                    PathBuf::from(OsString::from_vec(link[1..].to_vec()))
                } else {
                    resolved
                        .parent()
                        .unwrap_or_else(|| Path::new(""))
                        .join(OsStr::from_bytes(&link))
                };
            } else if metadata.is_dir() {
                return Ok(resolved.join(basename));
            } else {
                if !metadata.is_file() {
                    return Err(invalid());
                }
                return Ok(resolved);
            }
        }
        Err(io::Error::from_raw_os_error(40))
    }
}

fn mode_and_time(file: &File, mode: u32, modified: Modified) -> io::Result<()> {
    file.set_permissions(fs::Permissions::from_mode(mode))?;
    let modified = modified.system_time()?;
    file.set_times(
        fs::FileTimes::new()
            .set_accessed(modified)
            .set_modified(modified),
    )
}

struct HashInput<R> {
    input: R,
    digest: Sha256,
    length: u64,
}
impl<R: Read> Read for HashInput<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let count = self.input.read(output)?;
        self.digest.update(&output[..count]);
        self.length = self.length.checked_add(count as u64).ok_or_else(invalid)?;
        Ok(count)
    }
}

fn apply<R: Read>(
    root: &Root,
    target: &Path,
    is_directory: bool,
    host_basename: &OsStr,
    input: R,
    expected_sha256: [u8; 32],
    expected_length: u64,
) -> io::Result<Observations> {
    if root.protected(target) {
        return Err(control_boundary());
    }
    let mut observations = Observations::default();
    let destination = if is_directory {
        let (directory, resolved) = root.prepare_directory(target, &mut observations)?;
        if let Err(error) = root.clear(&directory, &resolved, &mut observations) {
            cleanup_error(error, &mut observations)?;
        }
        resolved
    } else {
        root.file_target(target, host_basename)?
    };
    let mut archive = Archive::new(HashInput {
        input,
        digest: Sha256::new(),
        length: 0,
    });
    let mut written = BTreeMap::<PathBuf, Written>::new();
    let mut directories = Vec::new();
    while let Some(member) = archive.next()? {
        root.held_directories.set(directories.len() as u64);
        let suffix = member.path.strip_prefix(target).map_err(|_| invalid())?;
        let placed = destination.join(suffix);
        if root.protected(&placed) {
            archive.body(&mut io::sink())?;
            observations.omitted = observations.omitted.checked_add(1).ok_or_else(invalid)?;
            continue;
        }
        if member.kind == b'5' {
            if member.length != 0 {
                return Err(invalid());
            }
            let (directory, resolved) = root.prepare_directory(&placed, &mut observations)?;
            let metadata = directory.metadata()?;
            ensure_nofile(directories.len() as u64 + 65)?;
            directories.try_reserve(1).map_err(|_| invalid())?;
            directories.push((resolved.clone(), directory, member.mode, member.modified));
            written.insert(
                member.path,
                Written {
                    path: resolved,
                    identity: (metadata.dev(), metadata.ino()),
                    is_directory: true,
                },
            );
            continue;
        }
        let (parent, name, resolved) = root.parent(&placed, true)?;
        if root.ancestor(&resolved) {
            return Err(control_boundary());
        }
        match member.kind {
            b'0' => {
                if let Some((anchor, _, _, _)) = root.leaf(&resolved)?
                    && anchor.metadata()?.is_dir()
                {
                    root.remove_existing(&parent, &name, &resolved, &mut observations)?;
                }
                let mut temporary = RawTemporary::new(&parent)?;
                archive.body(&mut temporary.file)?;
                mode_and_time(&temporary.file, member.mode, member.modified)?;
                temporary.file.sync_all()?;
                let metadata = temporary.file.metadata()?;
                temporary.publish(&name)?;
                written.insert(
                    member.path,
                    Written {
                        path: resolved,
                        identity: (metadata.dev(), metadata.ino()),
                        is_directory: false,
                    },
                );
            }
            b'2' => {
                let target = member.link.ok_or_else(invalid)?;
                let target = CString::new(target).map_err(|_| invalid())?;
                root.remove_existing(&parent, &name, &resolved, &mut observations)?;
                let name_c = CString::new(name.as_bytes()).map_err(|_| invalid())?;
                // SAFETY: destination parent is anchored; target is stored raw, never followed.
                if unsafe { symlinkat(target.as_ptr(), parent.as_raw_fd(), name_c.as_ptr()) } != 0 {
                    return Err(io::Error::last_os_error());
                }
                let anchor = open_raw(&parent, &name, O_PATH, 0)?;
                root.authority(&resolved, &anchor)?;
                let metadata = anchor.metadata()?;
                if !metadata.is_symlink() {
                    return Err(control_boundary());
                }
                mtime::pinned_time(&anchor, member.modified)?;
                written.insert(
                    member.path,
                    Written {
                        path: resolved,
                        identity: (metadata.dev(), metadata.ino()),
                        is_directory: false,
                    },
                );
            }
            b'1' => {
                let reference = relative(&member.link.ok_or_else(invalid)?)?;
                let reference = written.get(&reference).ok_or_else(invalid)?;
                if reference.is_directory {
                    return Err(invalid());
                }
                let (source_parent, source_name, source_path) =
                    root.parent(&reference.path, false)?;
                let source = open_raw(&source_parent, &source_name, O_PATH, 0)?;
                root.authority(&source_path, &source)?;
                let expected = source.metadata()?;
                if (expected.dev(), expected.ino()) != reference.identity {
                    return Err(control_boundary());
                }
                root.remove_existing(&parent, &name, &resolved, &mut observations)?;
                let from = CString::new(source_name.as_bytes()).map_err(|_| invalid())?;
                let to = CString::new(name.as_bytes()).map_err(|_| invalid())?;
                // SAFETY: linkat without FOLLOW links the raw selected inode, including symlinks.
                if unsafe {
                    linkat(
                        source_parent.as_raw_fd(),
                        from.as_ptr(),
                        parent.as_raw_fd(),
                        to.as_ptr(),
                        0,
                    )
                } != 0
                {
                    return Err(io::Error::last_os_error());
                }
                let actual = open_raw(&parent, &name, O_PATH, 0)?.metadata()?;
                if (actual.dev(), actual.ino()) != reference.identity {
                    let _ = unlink_raw(&parent, &name, false);
                    return Err(control_boundary());
                }
                if expected.is_file() {
                    mtime::pinned_regular_metadata(&source, member.mode, member.modified)?;
                }
                written.insert(
                    member.path,
                    Written {
                        path: resolved,
                        identity: reference.identity,
                        is_directory: false,
                    },
                );
            }
            _ => return Err(invalid()),
        }
    }
    if archive.input.length != expected_length || archive.input.digest.finish() != expected_sha256 {
        return Err(invalid());
    }
    // go-archive re-applies directory timestamps in archive order, not depth order.
    for (path, directory, mode, modified) in directories {
        if root.ancestor(&path) {
            continue;
        }
        mode_and_time(&directory, mode, modified)?;
        directory.sync_all()?;
    }
    Ok(observations)
}

unsafe extern "C" {
    fn symlinkat(target: *const c_char, directory: c_int, path: *const c_char) -> c_int;
}

#[cfg_attr(
    test,
    allow(
        dead_code,
        reason = "Partial helper unit-test inclusion omits the standalone dispatcher."
    )
)]
fn pin(file: &File, path: &Path) -> io::Result<File> {
    let mut directory = file.try_clone()?;
    let mut components = path.components().peekable();
    while let Some(component) = components.next() {
        let Component::Normal(component) = component else {
            return Err(invalid());
        };
        directory = open_raw(
            &directory,
            component,
            O_PATH
                | if components.peek().is_some() {
                    O_DIRECTORY
                } else {
                    0
                },
            0,
        )?;
    }
    Ok(directory)
}

#[cfg_attr(
    test,
    allow(
        dead_code,
        reason = "Partial helper unit-test inclusion omits the standalone dispatcher."
    )
)]
fn sha256(value: &str) -> io::Result<[u8; 32]> {
    if value.len() != 64
        || value
            .bytes()
            .any(|byte| !byte.is_ascii_digit() && !(b'a'..=b'f').contains(&byte))
    {
        return Err(invalid());
    }
    let mut digest = [0; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).map_err(|_| invalid())?;
    }
    Ok(digest)
}

/// A fixed private helper mode, reached only as an admitted Harness command.
/// Exit 83 identifies a protected-path redirect; other failures remain failures.
/// No artifact body, source pathname or link text is printed in diagnostics.
#[cfg_attr(
    test,
    allow(
        dead_code,
        reason = "Partial helper unit-test inclusion omits the standalone dispatcher."
    )
)]
pub(super) fn run(arguments: &[String]) -> io::Result<i32> {
    let [target, kind, basename, digest, length, protections @ ..] = arguments else {
        return Err(invalid());
    };
    let target = absolute(target)?;
    let is_directory = match kind.as_str() {
        "directory" => true,
        "file" => false,
        _ => return Err(invalid()),
    };
    let basename = relative(basename.as_bytes())?;
    if basename.components().count() != 1 {
        return Err(invalid());
    }
    let digest = sha256(digest)?;
    if length.is_empty() || !length.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid());
    }
    let length: u64 = length.parse().map_err(|_| invalid())?;
    if protections.is_empty() || protections.len() % 2 != 0 {
        return Err(invalid());
    }
    let file = File::open("/")?;
    let executable = fs::metadata("/proc/self/exe")?;
    let mut paths = Vec::new();
    paths
        .try_reserve_exact(protections.len() / 2)
        .map_err(|_| invalid())?;
    for protection in protections.as_chunks::<2>().0 {
        let subtree = match protection[0].as_str() {
            "--subtree" => true,
            "--leaf" => false,
            _ => return Err(invalid()),
        };
        let path = absolute(&protection[1])?;
        if path.as_os_str().is_empty() {
            return Err(invalid());
        }
        let anchor = pin(&file, &path)?;
        let metadata = anchor.metadata()?;
        if subtree && !metadata.is_dir() {
            return Err(invalid());
        }
        paths.push(Protection {
            path,
            subtree,
            identity: Some((metadata.dev(), metadata.ino())),
        });
    }
    let root = Root {
        file,
        protections: paths,
        executable: (executable.dev(), executable.ino()),
        held_directories: std::cell::Cell::new(0),
    };
    let result = apply(
        &root,
        &target,
        is_directory,
        basename.as_os_str(),
        io::stdin().lock(),
        digest,
        length,
    );
    match result {
        Ok(observations) => {
            writeln!(
                io::stdout().lock(),
                "artifact-restore-v1 {} {} {}",
                observations.omitted,
                observations.cleanup_errors,
                observations.mountpoints
            )?;
            Ok(0)
        }
        Err(error)
            if error
                .get_ref()
                .is_some_and(|cause| cause.is::<ControlBoundary>()) =>
        {
            Ok(83)
        }
        Err(error) => Err(error),
    }
}

impl<R: Read> Archive<R> {
    fn new(input: R) -> Self {
        Self {
            input,
            name: None,
            link: None,
            modified: None,
            remaining: 0,
            padding: 0,
        }
    }
    fn padding(&mut self) -> io::Result<()> {
        if self.remaining != 0 {
            return Err(invalid());
        }
        let mut bytes = [0; BLOCK];
        self.input.read_exact(&mut bytes[..self.padding])?;
        if bytes[..self.padding].iter().any(|byte| *byte != 0) {
            return Err(invalid());
        }
        self.padding = 0;
        Ok(())
    }
    fn body(&mut self, output: &mut impl Write) -> io::Result<()> {
        let mut bytes = [0; CHUNK];
        while self.remaining != 0 {
            let count = self.remaining.min(bytes.len() as u64) as usize;
            self.input.read_exact(&mut bytes[..count])?;
            output.write_all(&bytes[..count])?;
            self.remaining -= count as u64;
        }
        self.padding()
    }
    fn long_name(&mut self) -> io::Result<Vec<u8>> {
        let mut value = Vec::new();
        let mut bytes = [0; CHUNK];
        let mut terminated = false;
        // Retain only decoded name bytes, not an extension-sized raw buffer.
        // The producer emits a NUL terminator; padding and tails must be zero.
        while self.remaining != 0 {
            let count = self.remaining.min(bytes.len() as u64) as usize;
            self.input.read_exact(&mut bytes[..count])?;
            let end = if terminated {
                0
            } else {
                bytes[..count]
                    .iter()
                    .position(|byte| *byte == 0)
                    .unwrap_or(count)
            };
            value.try_reserve(end).map_err(|_| invalid())?;
            value.extend_from_slice(&bytes[..end]);
            if end != count {
                terminated = true;
                if bytes[end..count].iter().any(|byte| *byte != 0) {
                    return Err(invalid());
                }
            }
            self.remaining -= count as u64;
        }
        if !terminated {
            return Err(invalid());
        }
        self.padding()?;
        Ok(value)
    }
    fn next(&mut self) -> io::Result<Option<Member>> {
        self.padding()?;
        loop {
            let mut header = [0; BLOCK];
            self.input.read_exact(&mut header)?;
            if header.iter().all(|byte| *byte == 0) {
                if self.name.is_some() || self.link.is_some() || self.modified.is_some() {
                    return Err(invalid());
                }
                // Completion requires both end blocks and actual stdin EOF.
                self.input.read_exact(&mut header)?;
                if header.iter().any(|byte| *byte != 0) {
                    return Err(invalid());
                }
                let mut extra = [0; CHUNK];
                loop {
                    let count = self.input.read(&mut extra)?;
                    if count == 0 {
                        return Ok(None);
                    }
                    if extra[..count].iter().any(|byte| *byte != 0) {
                        return Err(invalid());
                    }
                }
            }
            let expected = number(&header[148..156])?;
            let actual = header
                .iter()
                .enumerate()
                .map(|(index, byte)| {
                    if (148..156).contains(&index) {
                        b' ' as u64
                    } else {
                        *byte as u64
                    }
                })
                .sum::<u64>();
            if actual != expected || &header[257..263] != b"ustar " {
                return Err(invalid());
            }
            let length = number(&header[124..136])?;
            self.remaining = length;
            self.padding = ((BLOCK as u64 - length % BLOCK as u64) % BLOCK as u64) as usize;
            match header[156] {
                b'x' => {
                    if self.modified.is_some() {
                        return Err(invalid());
                    }
                    self.modified = Some(mtime::read(&mut self.input, length)?);
                    self.remaining = 0;
                    self.padding()?;
                    continue;
                }
                b'L' => {
                    if self.name.is_some() {
                        return Err(invalid());
                    }
                    self.name = Some(self.long_name()?);
                    continue;
                }
                b'K' => {
                    if self.link.is_some() {
                        return Err(invalid());
                    }
                    self.link = Some(self.long_name()?);
                    continue;
                }
                b'0' | b'1' | b'2' | b'5' => {}
                _ => return Err(invalid()),
            }
            let path = relative(&self.name.take().unwrap_or(field(&header[..100])?))?;
            let link = self.link.take().unwrap_or(field(&header[157..257])?);
            let kind = header[156];
            if kind != b'0' && length != 0 {
                return Err(invalid());
            }
            if path.as_os_str().is_empty() && kind != b'5' {
                return Err(invalid());
            }
            if matches!(kind, b'1' | b'2') && link.is_empty() {
                return Err(invalid());
            }
            if !matches!(kind, b'1' | b'2') && !link.is_empty() {
                return Err(invalid());
            }
            let mode = u32::try_from(number(&header[100..108])?).map_err(|_| invalid())?;
            if mode & !0o7777 != 0 {
                return Err(invalid());
            }
            return Ok(Some(Member {
                path,
                link: matches!(kind, b'1' | b'2').then_some(link),
                kind,
                mode,
                length,
                modified: self
                    .modified
                    .take()
                    .unwrap_or(Modified::header(number(&header[136..148])?)),
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "aiperf-private-ingress-{}-{}",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
            Self(path)
        }
        fn root(&self) -> Root {
            fs::create_dir(self.0.join("helper")).unwrap();
            fs::write(self.0.join("helper/command-authority"), b"protected helper").unwrap();
            let metadata = fs::metadata(self.0.join("helper")).unwrap();
            Root {
                file: File::open(&self.0).unwrap(),
                protections: vec![Protection {
                    path: PathBuf::from("helper"),
                    subtree: true,
                    identity: Some((metadata.dev(), metadata.ino())),
                }],
                executable: (u64::MAX, u64::MAX),
                held_directories: std::cell::Cell::new(0),
            }
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    type Entry<'a> = (&'a [u8], u8, &'a [u8], &'a [u8]);
    fn archive(entries: &[Entry<'_>]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for (path, kind, link, data) in entries {
            let mut header = [0u8; BLOCK];
            header[..path.len()].copy_from_slice(path);
            header[100..108].copy_from_slice(if *kind == b'5' {
                b"0000755\0"
            } else {
                b"0000640\0"
            });
            header[124..136].copy_from_slice(format!("{:011o}\0", data.len()).as_bytes());
            header[136..148].copy_from_slice(b"00000000000\0");
            header[156] = *kind;
            header[157..157 + link.len()].copy_from_slice(link);
            header[257..263].copy_from_slice(b"ustar ");
            header[263..265].copy_from_slice(b" \0");
            header[148..156].fill(b' ');
            let sum: u64 = header.iter().map(|byte| *byte as u64).sum();
            header[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
            bytes.extend_from_slice(&header);
            bytes.extend_from_slice(data);
            bytes.resize(bytes.len() + (BLOCK - data.len() % BLOCK) % BLOCK, 0);
        }
        bytes.resize(bytes.len() + BLOCK * 2, 0);
        bytes
    }
    fn digest(bytes: &[u8]) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(bytes);
        hash.finish()
    }
    fn restore(
        root: &Root,
        target: &str,
        directory: bool,
        bytes: &[u8],
    ) -> io::Result<Observations> {
        apply(
            root,
            Path::new(target),
            directory,
            OsStr::new("host-file"),
            bytes,
            digest(bytes),
            bytes.len() as u64,
        )
    }

    #[test]
    fn canonical_pax_times_reach_files_raw_symlinks_and_hardlink_aliases() {
        let directory = Directory::new();
        let root = directory.root();
        let helper = fs::metadata(directory.0.join("helper/command-authority")).unwrap();
        let bytes = archive(&[
            (b"data", b'5', b"", b""),
            (b"PaxHeaders/mtime", b'x', b"", b"23 mtime=123.000000456\n"),
            (b"data/file", b'0', b"", b"A"),
            (b"PaxHeaders/mtime", b'x', b"", b"23 mtime=124.000000789\n"),
            (b"data/alias", b'1', b"data/file", b""),
            (b"PaxHeaders/mtime", b'x', b"", b"23 mtime=123.000000456\n"),
            (b"data/sym", b'2', b"../helper/command-authority", b""),
            (b"data/sym-alias", b'1', b"data/sym", b""),
        ]);
        restore(&root, "data", true, &bytes).unwrap();
        for leaf in ["file", "alias"] {
            let metadata = fs::symlink_metadata(directory.0.join("data").join(leaf)).unwrap();
            assert_eq!((metadata.mtime(), metadata.mtime_nsec()), (124, 789));
        }
        for leaf in ["sym", "sym-alias"] {
            let metadata = fs::symlink_metadata(directory.0.join("data").join(leaf)).unwrap();
            assert!(metadata.is_symlink());
            assert_eq!((metadata.mtime(), metadata.mtime_nsec()), (123, 456));
        }
        let after = fs::metadata(directory.0.join("helper/command-authority")).unwrap();
        assert_eq!(
            (helper.mtime(), helper.mtime_nsec(), helper.mode()),
            (after.mtime(), after.mtime_nsec(), after.mode())
        );
    }

    #[test]
    fn pinned_symlink_timestamp_survives_task_leaf_rename_and_replacement() {
        let directory = Directory::new();
        let root = directory.root();
        symlink("helper/command-authority", directory.0.join("link")).unwrap();
        let anchor = open_raw(&root.file, OsStr::new("link"), O_PATH, 0).unwrap();
        root.authority(Path::new("link"), &anchor).unwrap();
        fs::rename(directory.0.join("link"), directory.0.join("original")).unwrap();
        symlink("helper/command-authority", directory.0.join("link")).unwrap();
        let replacement = fs::symlink_metadata(directory.0.join("link")).unwrap();
        let helper = fs::metadata(directory.0.join("helper/command-authority")).unwrap();
        mtime::pinned_time(
            &anchor,
            Modified {
                seconds: 123,
                nanoseconds: 456,
            },
        )
        .unwrap();
        let original = fs::symlink_metadata(directory.0.join("original")).unwrap();
        assert_eq!((original.mtime(), original.mtime_nsec()), (123, 456));
        let after = fs::symlink_metadata(directory.0.join("link")).unwrap();
        assert_eq!(
            (replacement.mtime(), replacement.mtime_nsec()),
            (after.mtime(), after.mtime_nsec())
        );
        let after = fs::metadata(directory.0.join("helper/command-authority")).unwrap();
        assert_eq!(
            (helper.mtime(), helper.mtime_nsec()),
            (after.mtime(), after.mtime_nsec())
        );
    }

    #[test]
    fn noncanonical_or_unattached_pax_timestamp_records_are_rejected() {
        for record in [
            b"23 mtime=123.000000456\n".as_slice(),
            b"23 atime=123.000000456\n",
            b"23 mtime=123.000000456!",
            b"23 mtime=nan.000000000\n",
        ] {
            let bytes = archive(&[(b"PaxHeaders/mtime", b'x', b"", record)]);
            assert!(Archive::new(bytes.as_slice()).next().is_err());
        }
    }

    #[test]
    fn root_restore_preserves_protected_subtree_and_accepts_ordinary_tests_and_logs() {
        let directory = Directory::new();
        let root = directory.root();
        fs::write(directory.0.join("old"), b"old").unwrap();
        let bytes = archive(&[
            (b".", b'5', b"", b""),
            (b"helper", b'5', b"", b""),
            (b"helper/command-authority", b'0', b"", b"overwrite refused"),
            (b"tests", b'5', b"", b""),
            (b"tests/output", b'0', b"", b"tests allowed"),
            (b"logs", b'5', b"", b""),
            (b"logs/verifier", b'0', b"", b"logs allowed"),
        ]);
        let observations = restore(&root, "", true, &bytes).unwrap();
        assert!(observations.omitted > 0);
        assert_eq!(
            fs::read(directory.0.join("helper/command-authority")).unwrap(),
            b"protected helper"
        );
        assert_eq!(
            fs::read(directory.0.join("tests/output")).unwrap(),
            b"tests allowed"
        );
        assert_eq!(
            fs::read(directory.0.join("logs/verifier")).unwrap(),
            b"logs allowed"
        );
        assert!(!directory.0.join("old").exists());
    }

    #[test]
    fn raw_non_utf8_symlinks_and_hardlinks_restore_without_host_link_traversal() {
        let directory = Directory::new();
        let root = directory.root();
        let outside = Directory::new();
        fs::write(outside.0.join("canary"), b"unchanged").unwrap();
        let link = outside.0.join("canary");
        let bytes = archive(&[
            (b"data", b'5', b"", b""),
            (b"data/file", b'0', b"", b"bytes"),
            (b"data/alias", b'1', b"data/file", b""),
            (b"data/raw-\xff", b'2', link.as_os_str().as_bytes(), b""),
            (b"data/link-alias", b'1', b"data/raw-\xff", b""),
        ]);
        restore(&root, "data", true, &bytes).unwrap();
        let raw = directory.0.join(OsStr::from_bytes(b"data/raw-\xff"));
        assert_eq!(fs::read_link(&raw).unwrap(), link);
        assert_eq!(
            fs::symlink_metadata(&raw).unwrap().ino(),
            fs::symlink_metadata(directory.0.join("data/link-alias"))
                .unwrap()
                .ino()
        );
        assert_eq!(
            fs::metadata(directory.0.join("data/file")).unwrap().ino(),
            fs::metadata(directory.0.join("data/alias")).unwrap().ino()
        );
        assert_eq!(fs::read(outside.0.join("canary")).unwrap(), b"unchanged");
    }

    #[test]
    fn existing_symlink_parent_cannot_redirect_a_file_into_helper_controls() {
        let directory = Directory::new();
        let root = directory.root();
        symlink("helper", directory.0.join("redirect")).unwrap();
        let bytes = archive(&[(b"redirect/command-authority", b'0', b"", b"attack")]);
        let error = restore(&root, "redirect/command-authority", false, &bytes).unwrap_err();
        assert!(
            error
                .get_ref()
                .is_some_and(|cause| cause.is::<ControlBoundary>())
        );
        assert_eq!(
            fs::read(directory.0.join("helper/command-authority")).unwrap(),
            b"protected helper"
        );
    }

    #[test]
    fn early_eof_nonzero_tail_and_wrong_capture_digest_never_complete_ingress() {
        let directory = Directory::new();
        let root = directory.root();
        let bytes = archive(&[(b"file", b'0', b"", b"body")]);
        assert!(restore(&root, "file", false, &bytes[..BLOCK + 2]).is_err());
        let mut wrong_tail = bytes.clone();
        wrong_tail.push(1);
        assert!(restore(&root, "file", false, &wrong_tail).is_err());
        assert!(
            apply(
                &root,
                Path::new("file"),
                false,
                OsStr::new("host-file"),
                bytes.as_slice(),
                [0; 32],
                bytes.len() as u64
            )
            .is_err()
        );
    }

    #[test]
    fn decoder_streams_gnu_long_names_and_rejects_unknown_archive_history() {
        let name = [b"data/".as_slice(), &[b'x'; 200]].concat();
        let mut terminated = name.clone();
        terminated.push(0);
        let bytes = archive(&[
            (b"././@LongLink", b'L', b"", &terminated),
            (b"placeholder", b'0', b"", b"data"),
        ]);
        let mut decoder = Archive::new(bytes.as_slice());
        let member = decoder.next().unwrap().unwrap();
        assert_eq!(member.path.as_os_str().as_bytes(), name);
        let mut output = Vec::new();
        decoder.body(&mut output).unwrap();
        assert_eq!(output, b"data");
        assert!(decoder.next().unwrap().is_none());
        let bytes = archive(&[(b"pax", b'x', b"", b"unsupported private producer record")]);
        assert!(Archive::new(bytes.as_slice()).next().is_err());
        assert!(number(&[0, b'1']).is_err());
        assert_eq!(number(&[0x80, 0, 1]).unwrap(), 1);
    }
}
