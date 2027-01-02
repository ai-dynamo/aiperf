// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Shell-free identity and file operations for the standalone static helper.

#[cfg(not(aiperf_command_authority_standalone))]
use crate::model::wire::task::protocol::{
    self as task_protocol, ExportRequest, FrameKind, InstallRequest, MemberKind, ProtocolError,
    ResolveRequest, ResolvedUser, TransferMember,
};
#[cfg(aiperf_command_authority_standalone)]
use crate::task_protocol::{
    self, ExportRequest, FrameKind, InstallRequest, MemberKind, ProtocolError, ResolveRequest,
    ResolvedUser, TransferMember,
};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet, VecDeque},
    ffi::{CString, OsStr, OsString, c_char, c_int},
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            ffi::{OsStrExt, OsStringExt},
            fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
        },
    },
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

#[path = "operations/artifact_restore.rs"]
mod artifact_restore;
#[path = "operations/sha256.rs"]
mod sha256;
use sha256::Sha256;

const O_PATH: c_int = 0x200000;
const O_CLOEXEC: c_int = 0x80000;
const O_NOFOLLOW: c_int = 0x20000;
const O_DIRECTORY: c_int = 0x10000;
const O_NONBLOCK: c_int = 0x800;
const O_WRONLY: c_int = 1;
const O_CREAT: c_int = 0x40;
const O_EXCL: c_int = 0x80;
const AT_REMOVEDIR: c_int = 0x200;
const IDENTITY_BYTES: u64 = 1024 * 1024;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" {
    fn openat(dir: c_int, path: *const c_char, flags: c_int, mode: u32) -> c_int;
    fn mkdirat(dir: c_int, path: *const c_char, mode: u32) -> c_int;
    fn readlinkat(dir: c_int, path: *const c_char, buffer: *mut u8, length: usize) -> isize;
    fn renameat(from_dir: c_int, from: *const c_char, to_dir: c_int, to: *const c_char) -> c_int;
    fn unlinkat(dir: c_int, path: *const c_char, flags: c_int) -> c_int;
    fn linkat(
        from_dir: c_int,
        from: *const c_char,
        to_dir: c_int,
        to: *const c_char,
        flags: c_int,
    ) -> c_int;
    fn fchown(fd: c_int, uid: u32, gid: u32) -> c_int;
    fn geteuid() -> u32;
    fn getegid() -> u32;
    fn getgroups(size: c_int, groups: *mut u32) -> c_int;
    fn syscall(number: isize, ...) -> isize;
}

/// `renameat2` is a glibc symbol. musl's static `libc.a` provides only
/// `renameat`, so declaring the libc function leaves the macOS
/// `<arch>-unknown-linux-musl` cross build unable to link the mandatory helper.
/// Issue the syscall directly so both supported libc implementations link.
///
/// Unlike the pidfd calls in `supervisor`, this number is NOT shared by the two
/// helper architectures. Both values are stable Linux ABI.
#[cfg(target_arch = "x86_64")]
const SYS_RENAMEAT2: isize = 316;
#[cfg(target_arch = "aarch64")]
const SYS_RENAMEAT2: isize = 276;

/// Atomically rename `from` to `to` under held directory descriptors.
///
/// # Safety
/// `from` and `to` must be valid NUL-terminated C strings that stay live for
/// the call. The kernel validates them.
unsafe fn renameat2(
    from_dir: c_int,
    from: *const c_char,
    to_dir: c_int,
    to: *const c_char,
    flags: u32,
) -> c_int {
    // SAFETY: the caller upholds the pointer contract above.
    unsafe { syscall(SYS_RENAMEAT2, from_dir, from, to_dir, to, flags) as c_int }
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid helper operation")
}
fn wire(_: ProtocolError) -> io::Error {
    invalid()
}

/// Private final-view restore, separate from the link-rejecting Install protocol.
#[cfg_attr(
    test,
    allow(
        dead_code,
        reason = "Partial helper unit-test inclusion omits the standalone dispatcher."
    )
)]
pub fn restore_artifact(arguments: &[String]) -> io::Result<i32> {
    artifact_restore::run(arguments)
}

/// Linux RLIMIT_NOFILE (7 under the stable asm-generic ABI shared by both
/// helper targets) and its rlimit pair.
#[cfg(target_os = "linux")]
const RLIMIT_NOFILE: c_int = 7;
#[cfg(target_os = "linux")]
#[repr(C)]
struct Rlimit {
    cur: u64,
    max: u64,
}
#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn getrlimit(resource: c_int, rlim: *mut Rlimit) -> c_int;
    fn setrlimit(resource: c_int, rlim: *const Rlimit) -> c_int;
}

/// Raise the soft open-file limit to exactly a checked descriptor need, never
/// above the existing hard ceiling: an install holds the anchored parent and
/// the exclusive temporary for every staged file until the atomic publish, and
/// an export holds every inventoried member open for its re-read digest proof,
/// so a large transfer needs more descriptors than a 1024 soft default.
/// The need is actual demand, never an artificial inventory ceiling:
/// an install checks its declared members up front, and an export raises
/// incrementally as its inventory retains each member. A hard ceiling below
/// the actual need refuses the transfer before retaining further — an honest
/// refusal, never a partial transfer promised and revoked by EMFILE
/// mid-stage. Only framed transfer operations call this; an authored Start
/// child keeps the inherited soft limit.
#[cfg(target_os = "linux")]
fn ensure_nofile(needed: u64) -> io::Result<()> {
    let mut limit = Rlimit { cur: 0, max: 0 };
    // SAFETY: limit is a live Rlimit; getrlimit only writes it.
    if unsafe { getrlimit(RLIMIT_NOFILE, &mut limit) } != 0 {
        return Err(invalid());
    }
    if limit.cur >= needed {
        return Ok(());
    }
    if limit.max < needed {
        return Err(invalid());
    }
    let raised = Rlimit {
        cur: needed,
        max: limit.max,
    };
    // SAFETY: raised is a live Rlimit; the soft value stays within the hard ceiling.
    if unsafe { setrlimit(RLIMIT_NOFILE, &raised) } != 0 {
        return Err(invalid());
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn ensure_nofile(_needed: u64) -> io::Result<()> {
    Ok(())
}

/// An install holds two descriptors per staged file (anchored parent plus
/// exclusive temporary) and one per declared directory until the publish pass.
fn install_descriptors(request: &InstallRequest) -> u64 {
    let files = request
        .members
        .iter()
        .filter(|member| member.kind != MemberKind::Dir)
        .count() as u64;
    let directories = request.members.len() as u64 - files;
    // Base margin covers the root anchor, transport duplicates and the walk.
    64 + 2 * files + directories
}

fn name(value: &str) -> io::Result<CString> {
    CString::new(value).map_err(|_| invalid())
}

fn open_child(dir: &File, child: &str, flags: c_int, mode: u32) -> io::Result<File> {
    let child = name(child)?;
    // SAFETY: live directory descriptor and NUL-terminated path; returned FD is owned once.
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

fn directory(dir: &File, child: &str, create: bool) -> io::Result<File> {
    match open_child(dir, child, O_DIRECTORY, 0) {
        Ok(file) => Ok(file),
        Err(error) if create && error.kind() == io::ErrorKind::NotFound => {
            let child_c = name(child)?;
            // SAFETY: live anchored descriptor and valid basename.
            if unsafe { mkdirat(dir.as_raw_fd(), child_c.as_ptr(), 0o755) } != 0 {
                let error = io::Error::last_os_error();
                if error.kind() != io::ErrorKind::AlreadyExists {
                    return Err(error);
                }
            }
            open_child(dir, child, O_DIRECTORY, 0)
        }
        Err(error) => Err(error),
    }
}

fn root(path: &str, create: bool) -> io::Result<File> {
    if !path.starts_with('/') || path.contains('\0') {
        return Err(invalid());
    }
    let mut dir = File::open("/")?;
    if path != "/" {
        for part in path[1..].split('/') {
            if part.is_empty() || part == "." || part == ".." {
                return Err(invalid());
            }
            dir = directory(&dir, part, create)?;
        }
    }
    Ok(dir)
}

fn parent(root: &File, path: &str, create: bool) -> io::Result<(File, String)> {
    let mut parts = path.split('/').peekable();
    let mut dir = root.try_clone()?;
    while let Some(part) = parts.next() {
        if part.is_empty() || part == "." || part == ".." {
            return Err(invalid());
        }
        if parts.peek().is_none() {
            return Ok((dir, part.to_owned()));
        }
        dir = directory(&dir, part, create)?;
    }
    Err(invalid())
}

struct Temporary {
    dir: File,
    name: String,
    file: File,
    published: bool,
}
impl Temporary {
    fn new(dir: File) -> io::Result<Self> {
        for _ in 0..32 {
            let name = format!(
                ".aiperf-transfer-{}-{}",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            );
            match open_child(&dir, &name, O_WRONLY | O_CREAT | O_EXCL, 0o600) {
                Ok(file) => {
                    return Ok(Self {
                        dir,
                        name,
                        file,
                        published: false,
                    });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(invalid())
    }
    fn publish_native(&mut self, target: &str) -> io::Result<()> {
        let expected = self.file.metadata()?;
        let staged = open_child(&self.dir, &self.name, O_PATH, 0)?.metadata()?;
        if (expected.dev(), expected.ino()) != (staged.dev(), staged.ino()) {
            return Err(invalid());
        }
        let from = name(&self.name)?;
        let target_name = target;
        let target = name(target)?;
        // SAFETY: publication remains under this original held parent and never
        // replaces a bootstrap file, directory or dangling symbolic link.
        if unsafe {
            renameat2(
                self.dir.as_raw_fd(),
                from.as_ptr(),
                self.dir.as_raw_fd(),
                target.as_ptr(),
                1,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        self.published = true;
        let actual = open_child(&self.dir, target_name, O_PATH, 0)?.metadata()?;
        if (expected.dev(), expected.ino()) != (actual.dev(), actual.ino()) {
            return Err(invalid());
        }
        self.dir.sync_all()
    }

    fn publish(&mut self, target: &str) -> io::Result<()> {
        let from = name(&self.name)?;
        let target = name(target)?;
        // SAFETY: both names resolve under the same held directory FD; rename never follows target.
        if unsafe {
            renameat(
                self.dir.as_raw_fd(),
                from.as_ptr(),
                self.dir.as_raw_fd(),
                target.as_ptr(),
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        self.published = true;
        self.dir.sync_all()
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        if !self.published
            && let Ok(path) = name(&self.name)
        {
            // SAFETY: removes only our exclusive temporary basename beneath the retained FD.
            unsafe {
                unlinkat(self.dir.as_raw_fd(), path.as_ptr(), 0);
            }
        }
    }
}

fn ownership(file: &File, uid: u32, gid: u32, mode: u32) -> io::Result<()> {
    // SAFETY: fchown acts on the held file, not a re-resolved task path.
    if unsafe { fchown(file.as_raw_fd(), uid, gid) } != 0 {
        return Err(io::Error::last_os_error());
    }
    file.set_permissions(fs::Permissions::from_mode(mode))?;
    let actual = file.metadata()?;
    if actual.uid() != uid || actual.gid() != gid || actual.mode() & 0o7777 != mode {
        return Err(invalid());
    }
    Ok(())
}

fn install_directory(dir: &File, child: &str, uid: u32, gid: u32) -> io::Result<File> {
    match directory(dir, child, false) {
        Ok(file) => Ok(file),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let child_c = name(child)?;
            // SAFETY: the single name is anchored beneath the retained directory FD.
            if unsafe { mkdirat(dir.as_raw_fd(), child_c.as_ptr(), 0o700) } != 0 {
                return Err(io::Error::last_os_error());
            }
            let file = directory(dir, child, false)?;
            ownership(&file, uid, gid, 0o755)?;
            Ok(file)
        }
        Err(error) => Err(error),
    }
}

fn install_root(request: &InstallRequest) -> io::Result<File> {
    let mut dir = File::open("/")?;
    if request.root != "/" {
        for part in request.root[1..].split('/') {
            dir = install_directory(&dir, part, request.uid, request.gid)?;
        }
    }
    Ok(dir)
}

fn install_parent(root: &File, path: &str, uid: u32, gid: u32) -> io::Result<(File, String)> {
    let mut parts = path.split('/').peekable();
    let mut dir = root.try_clone()?;
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            return Ok((dir, part.to_owned()));
        }
        dir = install_directory(&dir, part, uid, gid)?;
    }
    Err(invalid())
}

fn clear_directory(dir: &File) -> io::Result<()> {
    // Enumerate a held directory FD, not a task-controlled pathname. Symlinks
    // are unlinked as entries, never traversed, and directory swaps fail closed.
    for entry in fs::read_dir(format!("/proc/self/fd/{}", dir.as_raw_fd()))? {
        let entry = entry?;
        let child = entry.file_name().into_string().map_err(|_| invalid())?;
        let child_c = name(&child)?;
        let flags = if entry.file_type()?.is_dir() {
            let nested = directory(dir, &child, false)?;
            clear_directory(&nested)?;
            AT_REMOVEDIR
        } else {
            0
        };
        // SAFETY: only a validated single entry below the retained FD is removed.
        if unsafe { unlinkat(dir.as_raw_fd(), child_c.as_ptr(), flags) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

struct PrivateRoot {
    parent: File,
    parent_path: String,
    target: String,
    temporary: String,
    file: File,
}
impl PrivateRoot {
    fn create(request: &InstallRequest) -> io::Result<Self> {
        request.validate_private_root().map_err(wire)?;
        let (parent_path, target) = request.root.rsplit_once('/').ok_or_else(invalid)?;
        let parent_path = if parent_path.is_empty() {
            "/"
        } else {
            parent_path
        };
        let parent = root(parent_path, false)?;
        // Refuse existing leaves, including dangling links, before consuming input.
        match open_child(&parent, target, O_PATH, 0) {
            Ok(_) => return Err(io::ErrorKind::AlreadyExists.into()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        for _ in 0..32 {
            let temporary = format!(
                ".aiperf-private-{}-{}",
                std::process::id(),
                NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
            );
            let child = name(&temporary)?;
            // SAFETY: exclusive creation under the retained no-follow parent.
            if unsafe { mkdirat(parent.as_raw_fd(), child.as_ptr(), 0o700) } != 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::AlreadyExists {
                    continue;
                }
                return Err(error);
            }
            let file = directory(&parent, &temporary, false)?;
            // Keep staging private to the helper until the entire inventory validates.
            // SAFETY: identity getters take no arguments and cannot fail.
            let (uid, gid) = unsafe { (geteuid(), getegid()) };
            let actual = file.metadata()?;
            if actual.uid() != uid || actual.mode() & 0o077 != 0 {
                return Err(invalid());
            }
            ownership(&file, uid, gid, 0o700)?;
            let private = Self {
                parent,
                parent_path: parent_path.to_owned(),
                target: target.to_owned(),
                temporary,
                file,
            };
            private.check(&private.temporary)?;
            return Ok(private);
        }
        Err(invalid())
    }

    fn check(&self, leaf: &str) -> io::Result<()> {
        let parent = root(&self.parent_path, false)?;
        let expected = self.parent.metadata()?;
        let actual = parent.metadata()?;
        if (expected.dev(), expected.ino()) != (actual.dev(), actual.ino()) {
            return Err(invalid());
        }
        let named = directory(&self.parent, leaf, false)?;
        let expected = self.file.metadata()?;
        let actual = named.metadata()?;
        if (expected.dev(), expected.ino()) != (actual.dev(), actual.ino())
            || actual.mode() & 0o7777 != 0o700
        {
            return Err(invalid());
        }
        Ok(())
    }

    fn publish(&self, uid: u32, gid: u32) -> io::Result<()> {
        ownership(&self.file, uid, gid, 0o700)?;
        self.file.sync_all()?;
        self.check(&self.temporary)?;
        let from = name(&self.temporary)?;
        let target = name(&self.target)?;
        // SAFETY: RENAME_NOREPLACE (1) atomically refuses every existing final leaf.
        if unsafe {
            renameat2(
                self.parent.as_raw_fd(),
                from.as_ptr(),
                self.parent.as_raw_fd(),
                target.as_ptr(),
                1,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        self.parent.sync_all()?;
        self.check(&self.target)?;
        let actual = self.file.metadata()?;
        if actual.uid() != uid || actual.gid() != gid {
            return Err(invalid());
        }
        Ok(())
    }
}

/// Keep the original private root/parent descriptors until explicit retirement.
/// Readiness is nonterminal: EOF, replacement or a failed archive never reports
/// successful retirement or clears a path reconstructed from descriptive data.
pub fn private_root_session(
    request: InstallRequest,
    input: &mut impl Read,
    output: &mut impl Write,
) -> io::Result<()> {
    let private = prepare_private_root(request.clone(), input)?;
    task_protocol::write_frame(&mut *output, FrameKind::PrivateRootReady, &[]).map_err(wire)?;
    loop {
        let frame = task_protocol::read_frame(&mut *input).map_err(wire)?;
        private.check(&private.target)?;
        let owner = private.file.metadata()?;
        if owner.uid() != request.uid || owner.gid() != request.gid {
            return Err(invalid());
        }
        match frame.kind {
            FrameKind::Export => {
                let export = ExportRequest::decode(&frame.payload).map_err(wire)?;
                if export.root != request.root
                    || export.paths.is_empty()
                    || export.paths.iter().any(|path| path == ".")
                {
                    return Err(invalid());
                }
                // Archive failure is a distinct suboperation. A protected Failed
                // frame settles it without pretending the root was retired.
                // Transport failure while writing that frame still exits hard.
                if export_held(&private.file, export, output, true).is_err() {
                    task_protocol::write_frame(&mut *output, FrameKind::Failed, &[])
                        .map_err(wire)?;
                }
            }
            FrameKind::RestorePrivateRoot => {
                let restored =
                    restore_native_stream(&private.file, request.uid, request.gid, input)?;
                private.check(&private.target)?;
                let owner = private.file.metadata()?;
                if owner.uid() != request.uid || owner.gid() != request.gid {
                    return Err(invalid());
                }
                task_protocol::write_frame(
                    &mut *output,
                    if restored {
                        FrameKind::TransferComplete
                    } else {
                        FrameKind::Failed
                    },
                    &[],
                )
                .map_err(wire)?;
            }
            FrameKind::RetirePrivateRoot => {
                retire_private_tree(&private.file, mount_id(&private.file)?)?;
                private.file.sync_all()?;
                private.check(&private.target)?;
                let target = name(&private.target)?;
                // SAFETY: only our original, still-held directory beneath its
                // original parent is removed. Replaced leaves fail the checks.
                if unsafe { unlinkat(private.parent.as_raw_fd(), target.as_ptr(), AT_REMOVEDIR) }
                    != 0
                {
                    return Err(io::Error::last_os_error());
                }
                private.parent.sync_all()?;
                match open_child(&private.parent, &private.target, O_PATH, 0) {
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        // The retire caller waits for this acknowledgement.
                        task_protocol::write_frame(&mut *output, FrameKind::TransferComplete, &[])
                            .map_err(wire)?;
                        return Ok(());
                    }
                    _ => return Err(invalid()),
                }
            }
            _ => return Err(invalid()),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeTimespec {
    seconds: i64,
    nanoseconds: i64,
}
unsafe extern "C" {
    fn utimensat(
        directory: c_int,
        path: *const c_char,
        times: *const NativeTimespec,
        flags: c_int,
    ) -> c_int;
    fn symlinkat(target: *const c_char, directory: c_int, path: *const c_char) -> c_int;
    fn fchownat(directory: c_int, path: *const c_char, uid: u32, gid: u32, flags: c_int) -> c_int;
}

fn native_time(file: &File, metadata: &task_protocol::PrivateArchiveMember) -> io::Result<()> {
    let path =
        CString::new(format!("/proc/self/fd/{}", file.as_raw_fd())).map_err(|_| invalid())?;
    let times = [NativeTimespec {
        seconds: metadata.modified_seconds,
        nanoseconds: i64::from(metadata.modified_nanoseconds),
    }; 2];
    // SAFETY: Linux proc_fd_link installs the held inode's f_path, including
    // the symlink inode itself, without walking its task-authored target.
    if unsafe { utimensat(-100, path.as_ptr(), times.as_ptr(), 0) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let actual = file.metadata()?;
    if actual.mtime() != metadata.modified_seconds
        || actual.mtime_nsec() != i64::from(metadata.modified_nanoseconds)
    {
        return Err(invalid());
    }
    Ok(())
}

fn native_parent(
    root: &File,
    path: &str,
    uid: u32,
    gid: u32,
    mount: u64,
) -> io::Result<(File, String)> {
    let mut parts = path.split('/').peekable();
    let mut current = root.try_clone()?;
    while let Some(part) = parts.next() {
        if part.is_empty() || part == "." || part == ".." || mount_id(&current)? != mount {
            return Err(invalid());
        }
        if parts.peek().is_none() {
            return Ok((current, part.to_owned()));
        }
        current = install_directory(&current, part, uid, gid)?;
    }
    Err(invalid())
}

fn native_empty_skeleton(directory: &File, mount: u64) -> io::Result<()> {
    if mount_id(directory)? != mount {
        return Err(invalid());
    }
    let original = directory.metadata()?;
    let mut current = directory.try_clone()?;
    let mut pending = entries(&current)?;
    let mut parents = Vec::new();
    loop {
        if let Some(child) = pending.pop() {
            let anchor = open_child(&current, &child, O_PATH, 0)?;
            let expected = anchor.metadata()?;
            if !expected.is_dir() {
                return Err(io::ErrorKind::AlreadyExists.into());
            }
            let nested = open_child(&anchor, ".", O_DIRECTORY, 0)?;
            let actual = nested.metadata()?;
            if (expected.dev(), expected.ino()) != (actual.dev(), actual.ino())
                || mount_id(&nested)? != mount
            {
                return Err(invalid());
            }
            let parent = current.metadata()?;
            // Retain names/identity data, not two descriptors per depth. The
            // original root remains held and every ascent validates the actual
            // parent and its original child link before using that parent.
            parents.push((
                (parent.dev(), parent.ino()),
                pending,
                child,
                (actual.dev(), actual.ino()),
            ));
            current = nested;
            pending = entries(&current)?;
        } else if let Some((expected_parent, next, child, expected_child)) = parents.pop() {
            let parent = open_child(&current, "..", O_DIRECTORY, 0)?;
            let actual = parent.metadata()?;
            if (actual.dev(), actual.ino()) != expected_parent || mount_id(&parent)? != mount {
                return Err(invalid());
            }
            let named = open_child(&parent, &child, O_PATH, 0)?;
            let actual = named.metadata()?;
            if (actual.dev(), actual.ino()) != expected_child || mount_id(&named)? != mount {
                return Err(invalid());
            }
            current = parent;
            pending = next;
        } else {
            let actual = current.metadata()?;
            return if (actual.dev(), actual.ino()) == (original.dev(), original.ino()) {
                Ok(())
            } else {
                Err(invalid())
            };
        }
    }
}

// A successfully drained refusal preserves the original helper's retirement
// control. Framing/truncation uncertainty instead exits hard and stays fenced.
fn restore_native_stream(
    root: &File,
    uid: u32,
    gid: u32,
    input: &mut impl Read,
) -> io::Result<bool> {
    let mount = mount_id(root)?;
    let mut seen = BTreeSet::new();
    let mut failed = false;
    let mut files = Vec::new();
    let mut links = Vec::new();
    let mut directories = Vec::new();
    loop {
        let frame = task_protocol::read_frame(&mut *input).map_err(wire)?;
        if frame.kind == FrameKind::Stop {
            return Ok(false);
        }
        if frame.kind == FrameKind::TransferComplete {
            break;
        }
        if frame.kind != FrameKind::PrivateArchiveManifest {
            return Err(invalid());
        }
        let members =
            task_protocol::decode_private_archive_members(&frame.payload).map_err(wire)?;
        if members.is_empty() {
            return Err(invalid());
        }
        for metadata in members {
            let member = &metadata.member;
            failed |= member.path == "." || !seen.insert(member.path.clone());
            let descriptors = 64u64
                .saturating_add((files.len() as u64).saturating_mul(2))
                .saturating_add(links.len() as u64)
                .saturating_add(directories.len() as u64);
            if !failed && ensure_nofile(descriptors.saturating_add(4)).is_err() {
                failed = true;
            }
            let parent = if failed {
                None
            } else {
                match native_parent(root, &member.path, uid, gid, mount) {
                    Ok(parent) => Some(parent),
                    Err(_) => {
                        failed = true;
                        None
                    }
                }
            };
            if member.kind == MemberKind::Dir {
                if let Some((parent, leaf)) = parent {
                    match install_directory(&parent, &leaf, uid, gid).and_then(|directory| {
                        native_empty_skeleton(&directory, mount)?;
                        Ok(directory)
                    }) {
                        Ok(directory) => directories.push((member.path.len(), directory, metadata)),
                        Err(_) => failed = true,
                    }
                }
                continue;
            }
            let mut temporary = None;
            let mut link = Vec::new();
            let mut destination = None;
            if let Some((parent, leaf)) = parent {
                match open_child(&parent, &leaf, O_PATH, 0) {
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        if member.kind == MemberKind::File {
                            match Temporary::new(parent) {
                                Ok(file) => {
                                    temporary = Some(file);
                                    destination = Some(leaf);
                                }
                                Err(_) => failed = true,
                            }
                        } else {
                            destination = Some(leaf);
                            links.push((parent, Vec::new(), String::new(), metadata.clone()));
                        }
                    }
                    _ => failed = true,
                }
            }
            let mut remaining = member.length;
            let mut digest = Sha256::new();
            while remaining != 0 {
                let data = task_protocol::read_frame(&mut *input).map_err(wire)?;
                if data.kind == FrameKind::Stop {
                    return Ok(false);
                }
                if data.kind != FrameKind::TransferData
                    || data.payload.is_empty()
                    || data.payload.len() as u64 > remaining
                {
                    return Err(invalid());
                }
                digest.update(&data.payload);
                if let Some(file) = temporary.as_mut()
                    && file.file.write_all(&data.payload).is_err()
                {
                    failed = true;
                }
                if member.kind == MemberKind::Symlink && destination.is_some() {
                    link.extend_from_slice(&data.payload);
                }
                remaining -= data.payload.len() as u64;
            }
            failed |= digest.finish() != member.sha256;
            if let Some(temporary) = temporary {
                if let Some(destination) = destination {
                    files.push((temporary, destination, metadata));
                }
            } else if member.kind == MemberKind::Symlink
                && let Some(destination) = destination
            {
                let target = CString::new(link).map_err(|_| invalid())?;
                let staged = links.last_mut().ok_or_else(invalid)?;
                staged.1 = target.into_bytes_with_nul();
                staged.2 = destination;
            }
        }
    }
    if failed {
        return Ok(false);
    }
    let published = (|| -> io::Result<()> {
        for (temporary, destination, metadata) in &mut files {
            let (named_parent, _) = parent(root, &metadata.member.path, false)?;
            let expected = temporary.dir.metadata()?;
            let actual = named_parent.metadata()?;
            if (expected.dev(), expected.ino()) != (actual.dev(), actual.ino()) {
                return Err(invalid());
            }
            // This private control is issued only after the original runtime
            // qualifies its sealed capture custody and actual successor lineage.
            // Unproven/import data never enters this privileged restore operation.
            ownership(
                &temporary.file,
                metadata.uid,
                metadata.gid,
                metadata.member.mode,
            )?;
            native_time(&temporary.file, metadata)?;
            temporary.file.sync_all()?;
            temporary.publish_native(destination)?;
        }
        for (parent, target, leaf, metadata) in links {
            let (named_parent, _) = self::parent(root, &metadata.member.path, false)?;
            let expected = parent.metadata()?;
            let actual = named_parent.metadata()?;
            if (expected.dev(), expected.ino()) != (actual.dev(), actual.ino()) {
                return Err(invalid());
            }
            let leaf = name(&leaf)?;
            // SAFETY: the target is NUL-terminated inert data; creation is
            // exclusive below the original held no-follow parent.
            if unsafe { symlinkat(target.as_ptr().cast(), parent.as_raw_fd(), leaf.as_ptr()) } != 0
            {
                return Err(io::Error::last_os_error());
            }
            let anchor = open_child(&parent, leaf.to_str().map_err(|_| invalid())?, O_PATH, 0)?;
            if !anchor.metadata()?.is_symlink() || mount_id(&anchor)? != mount {
                return Err(invalid());
            }
            // SAFETY: AT_EMPTY_PATH|AT_SYMLINK_NOFOLLOW addresses only this held
            // link inode; these owners came through the original sealed-capture
            // restore control, never an imported/unproven data-only operation.
            if unsafe {
                fchownat(
                    anchor.as_raw_fd(),
                    c"".as_ptr(),
                    metadata.uid,
                    metadata.gid,
                    0x1000 | 0x100,
                )
            } != 0
            {
                return Err(io::Error::last_os_error());
            }
            let actual = anchor.metadata()?;
            if actual.uid() != metadata.uid || actual.gid() != metadata.gid {
                return Err(invalid());
            }
            native_time(&anchor, &metadata)?;
            let expected = anchor.metadata()?;
            let actual = open_child(&parent, leaf.to_str().map_err(|_| invalid())?, O_PATH, 0)?
                .metadata()?;
            if (expected.dev(), expected.ino()) != (actual.dev(), actual.ino())
                || link_target(&anchor)? != target[..target.len() - 1]
            {
                return Err(invalid());
            }
            parent.sync_all()?;
        }
        directories.sort_by_key(|(depth, _, _)| std::cmp::Reverse(*depth));
        for (_, directory, metadata) in directories {
            ownership(&directory, metadata.uid, metadata.gid, metadata.member.mode)?;
            native_time(&directory, &metadata)?;
            let (named_parent, leaf) = parent(root, &metadata.member.path, false)?;
            let expected = directory.metadata()?;
            let actual = open_child(&named_parent, &leaf, O_DIRECTORY, 0)?.metadata()?;
            if (expected.dev(), expected.ino()) != (actual.dev(), actual.ino()) {
                return Err(invalid());
            }
            directory.sync_all()?;
        }
        root.sync_all()
    })();
    Ok(published.is_ok())
}

fn prepare_private_root(
    mut request: InstallRequest,
    input: &mut impl Read,
) -> io::Result<PrivateRoot> {
    request.validate_private_root().map_err(wire)?;
    ensure_nofile(install_descriptors(&request))?;
    let private = PrivateRoot::create(&request)?;
    // The root stays helper-owned until final publication, even when inventoried.
    request.members.retain(|member| member.path != ".");
    install_into(&request, &private.file, input)?;
    private.publish(request.uid, request.gid)?;
    Ok(private)
}

fn mount_id(file: &File) -> io::Result<u64> {
    // This proc entry describes our own held descriptor, not task-authored text.
    let mut value = String::new();
    File::open(format!("/proc/self/fdinfo/{}", file.as_raw_fd()))?
        .take(16 * 1024)
        .read_to_string(&mut value)?;
    let mut ids = value
        .lines()
        .filter_map(|line| line.strip_prefix("mnt_id:"));
    let id = ids
        .next()
        .ok_or_else(invalid)?
        .trim()
        .parse()
        .map_err(|_| invalid())?;
    if ids.next().is_some() {
        return Err(invalid());
    }
    Ok(id)
}

fn retire_private_tree(dir: &File, expected_mount: u64) -> io::Result<()> {
    if mount_id(dir)? != expected_mount {
        return Err(invalid());
    }
    for child in entries(dir)? {
        let held = open_child(dir, &child, O_PATH, 0)?;
        let metadata = held.metadata()?;
        let flags = if metadata.is_dir() {
            let nested = directory(dir, &child, false)?;
            let actual = nested.metadata()?;
            if (actual.dev(), actual.ino()) != (metadata.dev(), metadata.ino()) {
                return Err(invalid());
            }
            retire_private_tree(&nested, expected_mount)?;
            AT_REMOVEDIR
        } else {
            // Unlinking a non-directory entry never opens its payload, including
            // sockets/FIFOs left by an SDK. Foreign mounts still fail closed.
            if mount_id(&held)? != expected_mount {
                return Err(invalid());
            }
            0
        };
        let named = open_child(dir, &child, O_PATH, 0)?.metadata()?;
        if (named.dev(), named.ino()) != (metadata.dev(), metadata.ino()) {
            return Err(invalid());
        }
        let child = name(&child)?;
        // SAFETY: unlink acts on a single entry below the retained root tree,
        // never follows a link and refuses foreign mounts before recursion.
        if unsafe { unlinkat(dir.as_raw_fd(), child.as_ptr(), flags) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    dir.sync_all()
}

/// Install exact declared bytes; only an explicit input completion can publish files.
/// Declared members and newly created ancestors receive the explicit admitted owner.
pub fn install(request: InstallRequest, input: &mut impl Read) -> io::Result<()> {
    request.encode().map_err(wire)?;
    ensure_nofile(install_descriptors(&request))?;
    let root = install_root(&request)?;
    install_into(&request, &root, input)
}

fn install_into(request: &InstallRequest, root: &File, input: &mut impl Read) -> io::Result<()> {
    // Replacement is explicit, scoped to declared directory members, and never
    // traverses a task-controlled symlink. Like Harbor's empty_dirs, clearing
    // precedes upload; a failed upload leaves a failed, not reusable verifier.
    for path in &request.replace_directories {
        if path == "." {
            clear_directory(root)?;
        } else {
            let (dir, basename) = install_parent(root, path, request.uid, request.gid)?;
            let directory = install_directory(&dir, &basename, request.uid, request.gid)?;
            clear_directory(&directory)?;
        }
    }
    let mut staged = Vec::new();
    let mut directories = Vec::new();
    let mut pending = Vec::new();
    let mut offset = 0;
    for member in &request.members {
        if member.path == "." {
            directories.push((0, root.try_clone()?, member.mode));
            continue;
        }
        let (dir, basename) = install_parent(root, &member.path, request.uid, request.gid)?;
        if member.kind == MemberKind::Dir {
            let directory = install_directory(&dir, &basename, request.uid, request.gid)?;
            directories.push((member.path.len(), directory, member.mode));
            continue;
        }
        match open_child(&dir, &basename, O_NONBLOCK, 0) {
            Ok(file) => {
                if !file.metadata()?.is_file() {
                    return Err(invalid());
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        let mut temp = Temporary::new(dir)?;
        let mut remaining = member.length;
        let mut hash = Sha256::new();
        while remaining > 0 {
            if offset == pending.len() {
                let frame = task_protocol::read_frame(&mut *input).map_err(wire)?;
                if frame.kind != FrameKind::TransferData || frame.payload.is_empty() {
                    return Err(invalid());
                }
                pending = frame.payload;
                offset = 0;
            }
            let count = remaining.min((pending.len() - offset) as u64) as usize;
            let bytes = &pending[offset..offset + count];
            temp.file.write_all(bytes)?;
            hash.update(bytes);
            offset += count;
            remaining -= count as u64;
        }
        if hash.finish() != member.sha256 {
            return Err(invalid());
        }
        ownership(&temp.file, request.uid, request.gid, member.mode)?;
        temp.file.sync_all()?;
        staged.push((temp, basename));
    }
    if offset != pending.len() {
        return Err(invalid());
    }
    let end = task_protocol::read_frame(input).map_err(wire)?;
    if end.kind != FrameKind::TransferComplete {
        return Err(invalid());
    }
    for (temp, target) in &mut staged {
        temp.publish(target)?;
    }
    directories.sort_by_key(|(length, _, _)| std::cmp::Reverse(*length));
    for (_, directory, mode) in directories {
        ownership(&directory, request.uid, request.gid, mode)?;
        directory.sync_all()?;
    }
    Ok(())
}

struct Exported {
    member: TransferMember,
    file: File,
    link_target: Option<Vec<u8>>,
    modified_seconds: i64,
    modified_nanoseconds: u32,
    uid: u32,
    gid: u32,
}

fn link_target(file: &File) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; task_protocol::MAX_SYMLINK_BYTES + 1];
    // SAFETY: the empty path reads the held O_PATH|O_NOFOLLOW symlink itself;
    // the live output buffer has exactly the supplied capacity.
    let count = unsafe {
        readlinkat(
            file.as_raw_fd(),
            c"".as_ptr(),
            bytes.as_mut_ptr(),
            bytes.len(),
        )
    };
    if count < 0 {
        return Err(io::Error::last_os_error());
    }
    let count = count as usize;
    if count == 0 || count > task_protocol::MAX_SYMLINK_BYTES || bytes[..count].contains(&0) {
        return Err(invalid());
    }
    bytes.truncate(count);
    Ok(bytes)
}

fn export_components(path: &[u8]) -> io::Result<VecDeque<OsString>> {
    let mut components = VecDeque::new();
    components
        .try_reserve_exact(path.split(|byte| *byte == b'/').count())
        .map_err(|_| invalid())?;
    for component in path.split(|byte| *byte == b'/') {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(component.len())
            .map_err(|_| invalid())?;
        bytes.extend_from_slice(component);
        components.push_back(OsString::from_vec(bytes));
    }
    Ok(components)
}

fn export_authority(file: &File) -> io::Result<()> {
    let actual = fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
    if reserved_export_absolute(&actual) {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    let metadata = file.metadata()?;
    // Path aliases must not turn the running helper or its mounted authority
    // roots into task evidence. Compare inodes as well as the resolved name.
    let executable = fs::metadata("/proc/self/exe")?;
    if (metadata.dev(), metadata.ino()) == (executable.dev(), executable.ino()) {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    for path in ["/aiperf-command-authority", "/__aiperf_helper"] {
        match fs::symlink_metadata(path) {
            Ok(authority)
                if (metadata.dev(), metadata.ino()) == (authority.dev(), authority.ino()) =>
            {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Resolve only in the helper's actual task filesystem. Symlink target bytes
/// are walked explicitly: proc magic links never acquire their kernel FD/root
/// semantics, and an absolute target restarts at the task's /, not the source root.
fn export_resolve(base: &File, path: &OsStr, follow_final: bool) -> io::Result<File> {
    let mut current = if path.as_bytes().starts_with(b"/") {
        File::open("/")?
    } else {
        base.try_clone()?
    };
    export_authority(&current)?;
    let mut pending = export_components(path.as_bytes())?;
    let mut links = 0usize;
    while let Some(component) = pending.pop_front() {
        match component.as_bytes() {
            b"" | b"." => continue,
            b".." => {
                current = directory(&current, "..", false)?;
                export_authority(&current)?;
                continue;
            }
            _ => {}
        }
        let component = CString::new(component.as_bytes()).map_err(|_| invalid())?;
        // SAFETY: an anchored live directory and a single NUL-terminated component;
        // O_PATH|O_NOFOLLOW retains a link itself without executing its resolution.
        let fd = unsafe {
            openat(
                current.as_raw_fd(),
                component.as_ptr(),
                O_PATH | O_NOFOLLOW | O_CLOEXEC,
                0,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: this fresh descriptor is owned exactly once.
        let anchor = unsafe { File::from_raw_fd(fd) };
        export_authority(&anchor)?;
        let metadata = anchor.metadata()?;
        if metadata.is_symlink() && (follow_final || !pending.is_empty()) {
            links = links.checked_add(1).ok_or_else(invalid)?;
            // Linux MAXSYMLINKS is 40 for one pathname resolution.
            if links > 40 {
                return Err(io::Error::from_raw_os_error(40));
            }
            let target = link_target(&anchor)?;
            if target.starts_with(b"/") {
                current = File::open("/")?;
                export_authority(&current)?;
            }
            let mut next = export_components(&target)?;
            next.try_reserve(pending.len()).map_err(|_| invalid())?;
            next.append(&mut pending);
            pending = next;
        } else if pending.is_empty() {
            return Ok(anchor);
        } else {
            if !metadata.is_dir() {
                return Err(io::ErrorKind::NotADirectory.into());
            }
            current = open_child(&anchor, ".", O_DIRECTORY, 0)?;
            export_authority(&current)?;
        }
    }
    Ok(current)
}

fn export_open(anchor: File) -> io::Result<File> {
    export_authority(&anchor)?;
    let expected = anchor.metadata()?;
    let file = if expected.is_dir() {
        open_child(&anchor, ".", O_DIRECTORY, 0)?
    } else if expected.is_file() {
        // This proc reference is exclusively our retained descriptor, not a
        // task path or a task-selected magic-link interpretation.
        fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_CLOEXEC | O_NONBLOCK)
            .open(format!("/proc/self/fd/{}", anchor.as_raw_fd()))?
    } else if expected.is_symlink() {
        return Ok(anchor);
    } else {
        return Err(invalid());
    };
    let actual = file.metadata()?;
    if (actual.dev(), actual.ino()) != (expected.dev(), expected.ino()) {
        return Err(invalid());
    }
    export_authority(&file)?;
    Ok(file)
}

fn entries(dir: &File) -> io::Result<Vec<String>> {
    let mut result = Vec::new();
    // The proc path names our held FD, not any task-controlled path component.
    for entry in fs::read_dir(format!("/proc/self/fd/{}", dir.as_raw_fd()))? {
        let entry = entry?;
        let value = entry.file_name().into_string().map_err(|_| invalid())?;
        result.try_reserve(1).map_err(|_| invalid())?;
        result.push(value);
    }
    result.sort_unstable();
    Ok(result)
}

fn hash_file(file: &mut File, length: u64) -> io::Result<[u8; 32]> {
    let mut remaining = length;
    let mut buffer = [0; task_protocol::MAX_FRAME_BYTES];
    let mut hash = Sha256::new();
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..count])?;
        hash.update(&buffer[..count]);
        remaining -= count as u64;
    }
    let mut extra = [0];
    if file.read(&mut extra)? != 0 {
        return Err(invalid());
    }
    file.seek(SeekFrom::Start(0))?;
    Ok(hash.finish())
}

fn reserved_export_path(root: &str, relative: &str) -> bool {
    reserved_export_absolute(&Path::new(root).join(relative))
}

fn reserved_export_absolute(path: &Path) -> bool {
    path.starts_with("/aiperf-command-authority")
        || path.starts_with("/__aiperf_helper")
        || path
            .components()
            .any(|part| part.as_os_str() == ".aiperf-command-authority-source")
}

fn retain_path(path: &str) -> io::Result<String> {
    let mut retained = String::new();
    retained
        .try_reserve_exact(path.len())
        .map_err(|_| invalid())?;
    retained.push_str(path);
    Ok(retained)
}

fn inventory(
    root: &File,
    request: &ExportRequest,
    private_archive: bool,
) -> io::Result<(Vec<Exported>, Vec<String>)> {
    let mut omitted = Vec::new();
    let mut queue = if request.paths.is_empty() {
        entries(root)?
    } else {
        let mut paths = Vec::new();
        paths
            .try_reserve_exact(request.paths.len())
            .map_err(|_| invalid())?;
        for path in &request.paths {
            paths.push(retain_path(path)?);
        }
        paths
    };
    queue.sort_unstable();
    queue.reverse();
    // Membership alone uses hashing; traversal order remains the sorted queue.
    let mut seen = HashSet::new();
    let mut result = Vec::new();
    let mut total = 0u64;
    while let Some(path) = queue.pop() {
        // Preserve the explicit helper transfer filter before opening descendants.
        // Artifact GNU-tar selection remains on its separate task-side producer.
        if request.excludes_member(&path).map_err(wire)? {
            continue;
        }
        if seen.contains(&path) {
            continue;
        }
        seen.try_reserve(1).map_err(|_| invalid())?;
        seen.insert(retain_path(&path)?);
        if reserved_export_path(&request.root, &path) {
            if request.paths.contains(&path) {
                return Err(invalid());
            }
            continue;
        }
        if path.len() > 4096 {
            return Err(invalid());
        }
        result.try_reserve(1).map_err(|_| invalid())?;
        // Retain one descriptor per member for the re-read digest proof. Raise
        // only to actual demand; an insufficient OS hard limit still refuses.
        let needed = u64::try_from(result.len())
            .map_err(|_| invalid())?
            .checked_add(65)
            .ok_or_else(invalid)?;
        ensure_nofile(needed)?;
        let anchor = if private_archive {
            private_archive_anchor(root, &path)
        } else {
            export_resolve(root, OsStr::new(&path), false)
        };
        let opened = anchor.and_then(|mut anchor| {
            let metadata = anchor.metadata()?;
            if private_archive
                && !metadata.is_dir()
                && !metadata.is_file()
                && !metadata.is_symlink()
            {
                // Harbor's transfer filter omits dev/FIFO payloads. Retain an
                // explicit observation without opening/blocking the special node.
                omitted.push(retain_path(&path)?);
                return Ok(None);
            }
            if !private_archive && anchor.metadata()?.is_symlink() && request.paths.contains(&path)
            {
                // Harbor checks the selected source with test -d, then copies
                // source/. for a directory. Inner tree links are never expanded.
                match export_resolve(root, OsStr::new(&path), true) {
                    Ok(target) if target.metadata()?.is_dir() => anchor = target,
                    Ok(_) => {}
                    Err(error)
                        if matches!(
                            error.kind(),
                            io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                        ) || error.raw_os_error() == Some(40) => {}
                    Err(error) => return Err(error),
                }
            }
            export_open(anchor).map(Some)
        });
        let mut file = match opened {
            Ok(Some(file)) => file,
            Ok(None) => continue,
            Err(error)
                if error.kind() == io::ErrorKind::NotFound && request.paths.contains(&path) =>
            {
                continue;
            }
            Err(error) => return Err(error),
        };
        let metadata = file.metadata()?;
        let mut target = None;
        let (kind, length, sha256) = if metadata.is_symlink() {
            let bytes = link_target(&file)?;
            let mut hash = Sha256::new();
            hash.update(&bytes);
            let length = bytes.len() as u64;
            target = Some(bytes);
            (MemberKind::Symlink, length, hash.finish())
        } else if metadata.is_dir() {
            let children = entries(&file)?;
            queue.try_reserve(children.len()).map_err(|_| invalid())?;
            for child in children.into_iter().rev() {
                let length = path
                    .len()
                    .checked_add(child.len())
                    .and_then(|length| length.checked_add(1))
                    .ok_or_else(invalid)?;
                if length > 4096 {
                    return Err(invalid());
                }
                let mut relative = String::new();
                relative.try_reserve_exact(length).map_err(|_| invalid())?;
                if path != "." {
                    relative.push_str(&path);
                    relative.push('/');
                }
                relative.push_str(&child);
                queue.push(relative);
            }
            (MemberKind::Dir, 0, [0; 32])
        } else if metadata.is_file() {
            if total
                .checked_add(metadata.len())
                .is_none_or(|bytes| bytes > request.max_bytes)
            {
                return Err(invalid());
            }
            (
                MemberKind::File,
                metadata.len(),
                hash_file(&mut file, metadata.len())?,
            )
        } else {
            return Err(invalid());
        };
        total = total.checked_add(length).ok_or_else(invalid)?;
        if total > request.max_bytes {
            return Err(invalid());
        }
        result.push(Exported {
            member: TransferMember {
                path,
                kind,
                length,
                sha256,
                mode: metadata.mode() & 0o7777,
            },
            file,
            link_target: target,
            modified_seconds: metadata.mtime(),
            modified_nanoseconds: u32::try_from(metadata.mtime_nsec()).map_err(|_| invalid())?,
            uid: metadata.uid(),
            gid: metadata.gid(),
        });
    }
    Ok((result, omitted))
}

/// Export files and raw link targets, with a complete manifest before checked data.
/// Only explicitly selected missing paths are omitted; every other read failure fails.
pub fn export(request: ExportRequest, output: &mut impl Write) -> io::Result<()> {
    request.encode().map_err(wire)?;
    if reserved_export_path(&request.root, "") {
        return Err(invalid());
    }
    let root = export_open(export_resolve(
        &File::open("/")?,
        OsStr::new(&request.root),
        true,
    )?)?;
    if !root.metadata()?.is_dir() {
        return Err(io::ErrorKind::NotADirectory.into());
    }
    export_held(&root, request, output, false)
}

fn private_archive_anchor(root: &File, path: &str) -> io::Result<File> {
    let expected_mount = mount_id(root)?;
    let mut dir = root.try_clone()?;
    let mut components = path.split('/').peekable();
    while let Some(component) = components.next() {
        if component.is_empty() || component == "." || component == ".." {
            return Err(invalid());
        }
        if mount_id(&dir)? != expected_mount {
            return Err(invalid());
        }
        if components.peek().is_none() {
            let held = open_child(&dir, component, O_PATH, 0)?;
            if mount_id(&held)? != expected_mount {
                return Err(invalid());
            }
            return Ok(held);
        }
        dir = directory(&dir, component, false)?;
    }
    Err(invalid())
}

fn export_held(
    root: &File,
    request: ExportRequest,
    output: &mut impl Write,
    private_archive: bool,
) -> io::Result<()> {
    let (mut files, omitted) = inventory(root, &request, private_archive)?;
    if private_archive {
        write_manifest(
            omitted,
            FrameKind::PrivateArchiveOmissions,
            task_protocol::encode_private_archive_omissions,
            &mut *output,
        )?;
    }
    let mut members = Vec::new();
    members
        .try_reserve_exact(files.len())
        .map_err(|_| invalid())?;
    for entry in &files {
        members.push(TransferMember {
            path: retain_path(&entry.member.path)?,
            ..entry.member
        });
    }
    task_protocol::validate_members(&members).map_err(wire)?;
    if private_archive {
        let archive = files
            .iter()
            .map(|entry| task_protocol::PrivateArchiveMember {
                member: entry.member.clone(),
                modified_seconds: entry.modified_seconds,
                modified_nanoseconds: entry.modified_nanoseconds,
                uid: entry.uid,
                gid: entry.gid,
            });
        write_manifest(
            archive,
            FrameKind::PrivateArchiveManifest,
            task_protocol::encode_private_archive_members,
            output,
        )?;
    } else {
        write_manifest(
            members,
            FrameKind::TransferManifest,
            task_protocol::encode_members,
            output,
        )?;
    }
    let mut buffer = [0; task_protocol::MAX_FRAME_BYTES];
    for entry in &mut files {
        match entry.member.kind {
            MemberKind::Dir => continue,
            MemberKind::Symlink => {
                let target = entry.link_target.as_ref().ok_or_else(invalid)?;
                if link_target(&entry.file)? != *target {
                    return Err(invalid());
                }
                task_protocol::write_frame(&mut *output, FrameKind::TransferData, target)
                    .map_err(wire)?;
                continue;
            }
            MemberKind::File => {}
        }
        let mut remaining = entry.member.length;
        let mut hash = Sha256::new();
        while remaining > 0 {
            let count = remaining.min(buffer.len() as u64) as usize;
            entry.file.read_exact(&mut buffer[..count])?;
            hash.update(&buffer[..count]);
            task_protocol::write_frame(&mut *output, FrameKind::TransferData, &buffer[..count])
                .map_err(wire)?;
            remaining -= count as u64;
        }
        let mut extra = [0];
        if entry.file.read(&mut extra)? != 0 || hash.finish() != entry.member.sha256 {
            return Err(invalid());
        }
    }
    if private_archive {
        for entry in &files {
            let actual = entry.file.metadata()?;
            if actual.mtime() != entry.modified_seconds
                || actual.mtime_nsec() != i64::from(entry.modified_nanoseconds)
                || actual.mode() & 0o7777 != entry.member.mode
                || actual.uid() != entry.uid
                || actual.gid() != entry.gid
            {
                return Err(invalid());
            }
        }
    }
    task_protocol::write_frame(output, FrameKind::TransferComplete, &[]).map_err(wire)
}

fn write_manifest<T>(
    members: impl IntoIterator<Item = T>,
    kind: FrameKind,
    encode: fn(&[T]) -> Result<Vec<u8>, ProtocolError>,
    output: &mut impl Write,
) -> io::Result<()> {
    let mut chunk = Vec::new();
    for member in members {
        chunk.try_reserve(1).map_err(|_| invalid())?;
        chunk.push(member);
        if encode(&chunk).is_err() {
            let last = chunk.pop().ok_or_else(invalid)?;
            task_protocol::write_frame(&mut *output, kind, &encode(&chunk).map_err(wire)?)
                .map_err(wire)?;
            chunk.clear();
            chunk.push(last);
        }
    }
    task_protocol::write_frame(output, kind, &encode(&chunk).map_err(wire)?).map_err(wire)
}

fn database(path: &str) -> io::Result<String> {
    let (directory_path, basename) = path.rsplit_once('/').ok_or_else(invalid)?;
    let dir = root(directory_path, false)?;
    let file = open_child(&dir, basename, O_NONBLOCK, 0)?;
    if !file.metadata()?.is_file() {
        return Err(invalid());
    }
    let mut bytes = Vec::new();
    file.take(IDENTITY_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > IDENTITY_BYTES || bytes.contains(&0) {
        return Err(invalid());
    }
    String::from_utf8(bytes).map_err(|_| invalid())
}

fn numeric(value: &str) -> Option<u32> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    value.parse().ok()
}

/// Numeric spec values use Docker's accepted range (moby parseNumeric:
/// 0..=i32::MAX); an out-of-range numeric user or group spec refuses rather
/// than resolving to an identity Docker would reject.
fn numeric_spec(value: &str) -> Option<u32> {
    numeric(value).filter(|id| *id <= i32::MAX as u32)
}

/// passwd row in file order; empty home/shell mean the Linux account defaults
/// (man 5 passwd: an empty shell field is /bin/sh, an empty home is /), never
/// a resolution failure.
struct PasswdEntry<'a> {
    name: &'a str,
    uid: u32,
    gid: u32,
    home: &'a str,
    shell: &'a str,
}

fn resolve_databases(spec: &str, passwd: &str, group: &str) -> io::Result<ResolvedUser> {
    let parts: Vec<_> = spec.split(':').collect();
    if parts.len() > 2 || parts.iter().any(|part| part.is_empty()) {
        return Err(invalid());
    }
    // File order is preserved: Docker's resolver (moby/sys/user GetExecUser)
    // resolves a numeric spec to the FIRST row with that uid, so same-uid
    // aliases are exact-name lookups, not ambiguity. Only a duplicated name
    // resolves two ways, and refuses.
    let mut names = BTreeSet::new();
    let mut entries = Vec::new();
    for line in passwd
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
    {
        let fields: Vec<_> = line.split(':').collect();
        if fields.len() != 7 {
            return Err(invalid());
        }
        let entry = PasswdEntry {
            name: fields[0],
            uid: numeric(fields[2]).ok_or_else(invalid)?,
            gid: numeric(fields[3]).ok_or_else(invalid)?,
            home: fields[5],
            shell: fields[6],
        };
        if !names.insert(entry.name) {
            return Err(invalid());
        }
        entries.push(entry);
    }
    let spec_uid = numeric_spec(parts[0]);
    let resolved = if let Some(uid) = spec_uid {
        entries.iter().find(|entry| entry.uid == uid)
    } else {
        entries.iter().find(|entry| entry.name == parts[0])
    };
    // A numeric user with no passwd row is Docker's default identity for an
    // unresolved numeric USER: the numeric uid, gid 0, and the Linux default
    // home/shell (its supplementary set is exactly the primary gid, added
    // below). Only a NAME with no row refuses (Docker: "unable to find
    // user").
    let (username, uid, primary_gid, home, shell) = match (resolved, spec_uid) {
        (Some(entry), _) => (
            Some(entry.name),
            entry.uid,
            entry.gid,
            entry.home,
            entry.shell,
        ),
        (None, Some(uid)) => (None, uid, 0, "/", "/bin/sh"),
        (None, None) => return Err(invalid()),
    };
    let mut groups = BTreeMap::new();
    let mut supplemental = BTreeSet::new();
    for line in group
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
    {
        let fields: Vec<_> = line.split(':').collect();
        if fields.len() != 4 {
            return Err(invalid());
        }
        let gid = numeric(fields[2]).ok_or_else(invalid)?;
        if groups.insert(fields[0], gid).is_some() {
            return Err(invalid());
        }
        // Membership supplements apply only in the implicit form, exactly as
        // Docker's resolver (moby GetExecUser assigns Sgids only when no group
        // argument was given): a numeric spec without a passwd row has none,
        // and an explicit user:group pins the group set to the primary gid.
        // Separately authored supplementary groups are a phase-context layer
        // input, not this resolution.
        if parts.get(1).is_none()
            && let Some(username) = username
            && fields[3].split(',').any(|name| name == username)
        {
            supplemental.insert(gid);
        }
    }
    let gid = match parts.get(1) {
        Some(group) => match numeric_spec(group) {
            Some(gid) => gid,
            None => groups.get(group).copied().ok_or_else(invalid)?,
        },
        None => primary_gid,
    };
    // Docker prepends the resolved primary gid to AdditionalGids. Retain it
    // in the canonical wire set, including explicit user:group and rowless
    // numeric selectors. Membership expansion applies only without a group
    // override; a rowless numeric uid without an override has the set [0].
    supplemental.insert(gid);
    let user = ResolvedUser {
        uid,
        gid,
        groups: supplemental.into_iter().collect(),
        home: if home.is_empty() { "/" } else { home }.to_owned(),
        shell: if shell.is_empty() { "/bin/sh" } else { shell }.to_owned(),
    };
    user.encode().map_err(wire)?;
    Ok(user)
}

/// Resolve actual bounded task passwd/group databases, without NSS or root substitution.
pub fn resolve(request: ResolveRequest) -> io::Result<ResolvedUser> {
    request.encode().map_err(wire)?;
    resolve_databases(
        &request.name,
        &database("/etc/passwd")?,
        &database("/etc/group")?,
    )
}

/// Supplementary groups on the wire are the kernel's actual observed set,
/// sorted and deduplicated — INCLUDING the primary gid when the runtime
/// installed it (Docker's daemon-exec identity carries the primary gid in
/// AdditionalGids, so a default root identity reports getgroups [0]; dropping
/// it here would make a later Start setgroups lose observable identity). The
/// wire encode bound refuses an over-large kernel set honestly rather than
/// truncating it.
fn canonical_groups(mut groups: Vec<u32>) -> io::Result<Vec<u32>> {
    groups.sort_unstable();
    groups.dedup();
    if groups.len() > 256 {
        return Err(invalid());
    }
    Ok(groups)
}

/// Snapshot this process's actual kernel identity (the daemon-exec identity).
/// The uid, gid and supplementary groups come from the kernel alone — never
/// from passwd/group membership and never from a HOME environment value, so
/// an authored image identity (including an empty or relative authored HOME)
/// is reported raw by the caller's overlay instead of being invented here.
/// The observed group set is preserved exactly (sorted, deduplicated, and
/// bounded by the wire limit), including the primary gid when the runtime
/// installed it as a supplementary group. Only the home/shell metadata come
/// from the bounded passwd lookup for the observed numeric uid, preserving
/// the ResolvedUser field meanings; a uid with no passwd row keeps the Linux
/// default home/shell exactly as the resolve path defines them.
pub fn current_identity() -> io::Result<ResolvedUser> {
    // SAFETY: geteuid/getegid take no arguments and cannot fail.
    let uid = unsafe { geteuid() };
    let gid = unsafe { getegid() };
    // SAFETY: a null buffer with size 0 reports the exact group count.
    let count = unsafe { getgroups(0, std::ptr::null_mut()) };
    if count < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut groups = vec![0u32; count as usize];
    // SAFETY: groups is a live buffer of count entries; the process is
    // single-threaded so the set cannot change between the two calls.
    let filled = unsafe { getgroups(count, groups.as_mut_ptr()) };
    if filled < 0 {
        return Err(io::Error::last_os_error());
    }
    groups.truncate(filled as usize);
    let groups = canonical_groups(groups)?;
    let lookup = resolve(ResolveRequest {
        name: uid.to_string(),
    })?;
    let user = ResolvedUser {
        uid,
        gid,
        groups,
        home: lookup.home,
        shell: lookup.shell,
    };
    user.encode().map_err(wire)?;
    Ok(user)
}

fn static_elf(source: &mut File) -> io::Result<()> {
    let mut header = [0u8; 64];
    source.read_exact(&mut header)?;
    if &header[..7] != b"\x7fELF\x02\x01\x01" || u16::from_le_bytes([header[52], header[53]]) != 64
    {
        return Err(invalid());
    }
    let machine = u16::from_le_bytes([header[18], header[19]]);
    let expected_machine = if cfg!(target_arch = "x86_64") {
        62
    } else if cfg!(target_arch = "aarch64") {
        183
    } else {
        return Err(invalid());
    };
    let kind = u16::from_le_bytes([header[16], header[17]]);
    if machine != expected_machine || !matches!(kind, 2 | 3) {
        return Err(invalid());
    }
    let offset = u64::from_le_bytes(header[32..40].try_into().map_err(|_| invalid())?);
    let size = u16::from_le_bytes([header[54], header[55]]) as u64;
    let count = u16::from_le_bytes([header[56], header[57]]) as u64;
    if size != 56
        || count == 0
        || count > 4096
        || offset
            .checked_add(count * size)
            .is_none_or(|end| end > source.metadata().map_or(0, |m| m.len()))
    {
        return Err(invalid());
    }
    source.seek(SeekFrom::Start(offset))?;
    let mut program = [0; 56];
    for _ in 0..count {
        source.read_exact(&mut program)?;
        if u32::from_le_bytes(program[..4].try_into().map_err(|_| invalid())?) == 3 {
            return Err(invalid());
        }
    }
    source.seek(SeekFrom::Start(0))?;
    Ok(())
}

/// Copy this running static binary into an anchored directory and verify its digest.
/// Publication is atomic; no shell, loader or task-image utility participates.
pub fn install_self(destination: &Path, expected_sha256: &str) -> io::Result<()> {
    if expected_sha256.len() != 64
        || !expected_sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(invalid());
    }
    let mut expected = [0; 32];
    for (index, value) in expected.iter_mut().enumerate() {
        *value = u8::from_str_radix(&expected_sha256[index * 2..index * 2 + 2], 16)
            .map_err(|_| invalid())?;
    }
    let destination = destination.to_str().ok_or_else(invalid)?;
    let (dir, target) = parent(
        &File::open("/")?,
        destination.strip_prefix('/').ok_or_else(invalid)?,
        false,
    )?;
    let mut source = File::open("/proc/self/exe")?;
    let length = source.metadata()?.len();
    if length == 0 || length > 256 * 1024 * 1024 {
        return Err(invalid());
    }
    static_elf(&mut source)?;
    let digest = hash_file(&mut source, length)?;
    if digest != expected {
        return Err(invalid());
    }
    let mut temp = Temporary::new(dir)?;
    let mut remaining = length;
    let mut buffer = [0; task_protocol::MAX_FRAME_BYTES];
    let mut copied = Sha256::new();
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        source.read_exact(&mut buffer[..count])?;
        copied.update(&buffer[..count]);
        temp.file.write_all(&buffer[..count])?;
        remaining -= count as u64;
    }
    if copied.finish() != expected {
        return Err(invalid());
    }
    let metadata = temp.file.metadata()?;
    ownership(&temp.file, metadata.uid(), metadata.gid(), 0o755)?;
    temp.file.sync_all()?;
    // Reopen the exclusive temporary with no-follow and verify the bytes on disk.
    let mut verified = open_child(&temp.dir, &temp.name, O_NONBLOCK, 0)?;
    if hash_file(&mut verified, length)? != expected {
        return Err(invalid());
    }
    let from = name(&temp.name)?;
    let target = name(&target)?;
    // SAFETY: atomic exclusive publication of our verified inode under the held directory.
    if unsafe {
        linkat(
            temp.dir.as_raw_fd(),
            from.as_ptr(),
            temp.dir.as_raw_fd(),
            target.as_ptr(),
            0,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    temp.dir.sync_all()?;
    // Drop removes the private temporary link, never the published destination.
    Ok(())
}

#[cfg(test)]
#[path = "operations/tests.rs"]
mod tests;
