// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Handle-relative Windows filesystem primitives.
//!
//! Win32's `CreateFileW`, `MoveFileExW` and `RemoveDirectoryW` address entries
//! by pathname, so a retained directory handle cannot by itself pin the
//! namespace an operation acts in: an actor that can reach the parent can
//! substitute a component between the open and the effect, and the operation
//! then acts on the successor. The NT layer beneath Win32 takes the parent
//! directory as a handle instead. `NtCreateFile` with
//! `ObjectAttributes::RootDirectory` is the `mkdirat`/`openat` equivalent, and
//! `NtSetInformationFile` with `FileRenameInformation` — `RootDirectory` plus
//! `ReplaceIfExists = 0` — is an atomic rename that creates the destination
//! entry or fails, with no pathname anywhere in the operation. Cleanup is the
//! same shape: the delete disposition is set on the descriptor that pins the
//! entry, so no name is resolved to find it.
//!
//! The FFI here is `unsafe` over the NT and kernel32 ABI. The safety
//! obligation at each call site is that every retained handle outlives the
//! call and every name is one checked component of its parent's namespace;
//! [`open_relative`], [`rename_no_replace`], and [`rename_replace`] enforce the
//! second themselves. The helpers around the FFI — the access-mask functions,
//! `trailing_separators_trimmed`, `wide_component` and [`ensure_kind`] — are
//! safe `fn`s with no unsafe obligation of their own.
//!
//! This is the one owner of that FFI for the workspace: this crate's
//! [`crate::fsio::staged_dir`], `aiperf`'s profile artifact root, and
//! `aiperf_results::export`'s aggregate directory publication all build on it, so they
//! cannot drift into different notions of what a pinned Windows directory
//! operation is.

use std::ffi::{OsStr, OsString, c_void};
use std::fs::File;
use std::io;
use std::mem::{align_of, offset_of, size_of, size_of_val};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};
use std::path::Path;
use std::ptr;

/// The `IoStatusBlock::information` value `NtCreateFile` reports when it
/// created the entry rather than opening an existing one.
pub const FILE_CREATED: usize = 2;

/// Open an existing entry, failing if it is absent.
pub const FILE_OPEN: u32 = 1;
/// Create the entry, failing if it is present.
pub const FILE_CREATE: u32 = 2;
/// Open the entry, creating it if it is absent.
pub const FILE_OPEN_IF: u32 = 3;

/// Require the entry to be a directory.
pub const FILE_DIRECTORY_FILE: u32 = 0x0000_0001;
/// Require the entry not to be a directory.
pub const FILE_NON_DIRECTORY_FILE: u32 = 0x0000_0040;

/// The file attribute a created directory is given.
pub const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
/// The file attribute a created regular file is given.
pub const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;

/// Read the entry's data.
pub const FILE_READ_DATA: u32 = 0x0001;
/// Write the entry's data.
pub const FILE_WRITE_DATA: u32 = 0x0002;
/// Append to the entry's data.
pub const FILE_APPEND_DATA: u32 = 0x0004;
/// Read the entry's attributes.
pub const FILE_READ_ATTRIBUTES: u32 = 0x0080;
/// Write the entry's attributes, and flush it.
pub const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
/// Delete the entry, or set its delete disposition.
pub const DELETE_ACCESS: u32 = 0x0001_0000;
/// Wait on the entry's handle.
pub const SYNCHRONIZE_ACCESS: u32 = 0x0010_0000;

const FILE_LIST_DIRECTORY: u32 = 0x0000_0001;
const FILE_ADD_FILE: u32 = 0x0000_0002;
const FILE_ADD_SUBDIRECTORY: u32 = 0x0000_0004;
const FILE_TRAVERSE: u32 = 0x0000_0020;
const FILE_DELETE_CHILD: u32 = 0x0000_0040;

const FILE_SHARE_READ: u32 = 0x0000_0001;
const FILE_SHARE_WRITE: u32 = 0x0000_0002;
const FILE_SHARE_DELETE: u32 = 0x0000_0004;
const FILE_SHARE_ALL: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x0000_0020;
const FILE_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
const OBJ_CASE_INSENSITIVE: u32 = 0x0000_0040;

const FILE_ATTRIBUTE_TAG_INFO_CLASS: i32 = 9;

/// `FSCTL_GET_REPARSE_POINT`: read the reparse data of the entry a handle pins.
const FSCTL_GET_REPARSE_POINT: u32 = 0x0009_00A8;
/// `MAXIMUM_REPARSE_DATA_BUFFER_SIZE`: the most reparse data an entry carries.
const MAXIMUM_REPARSE_DATA_BUFFER_SIZE: usize = 16 * 1024;
const FILE_RENAME_INFORMATION_CLASS: u32 = 10;
const FILE_RENAME_INFORMATION_EX_CLASS: u32 = 65;
const FILE_RENAME_REPLACE_IF_EXISTS: u32 = 0x0000_0001;
const FILE_RENAME_POSIX_SEMANTICS: u32 = 0x0000_0002;
const FILE_DISPOSITION_INFORMATION_CLASS: u32 = 13;
const FILE_NAMES_INFORMATION_CLASS: u32 = 12;
const STATUS_NO_MORE_FILES: i32 = 0x8000_0006_u32 as i32;
const STATUS_NOT_IMPLEMENTED: i32 = 0xC000_0002_u32 as i32;
const STATUS_INVALID_INFO_CLASS: i32 = 0xC000_0003_u32 as i32;
const STATUS_INVALID_PARAMETER: i32 = 0xC000_000D_u32 as i32;
const STATUS_INVALID_DEVICE_REQUEST: i32 = 0xC000_0010_u32 as i32;
const STATUS_NOT_SUPPORTED: i32 = 0xC000_00BB_u32 as i32;

#[repr(C)]
struct UnicodeString {
    length: u16,
    maximum_length: u16,
    buffer: *mut u16,
}

#[repr(C)]
struct ObjectAttributes {
    length: u32,
    root_directory: RawHandle,
    object_name: *mut UnicodeString,
    attributes: u32,
    security_descriptor: *mut c_void,
    security_quality_of_service: *mut c_void,
}

#[repr(C)]
struct IoStatusBlock {
    status_or_pointer: isize,
    information: usize,
}

/// The attributes and reparse tag `GetFileInformationByHandleEx` reports.
#[repr(C)]
pub struct FileAttributes {
    /// The `FILE_ATTRIBUTE_*` bit set.
    pub file_attributes: u32,
    /// The reparse tag, meaningful only when [`Self::is_reparse_point`].
    pub reparse_tag: u32,
}

impl FileAttributes {
    /// Whether the entry is a directory.
    #[must_use]
    pub fn is_directory(&self) -> bool {
        self.file_attributes & FILE_ATTRIBUTE_DIRECTORY != 0
    }

    /// Whether the entry is a reparse point (a junction, symlink or similar).
    #[must_use]
    pub fn is_reparse_point(&self) -> bool {
        self.file_attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
}

/// The stable filesystem identity of one entry, read from its retained handle.
///
/// This is the Windows counterpart of a Unix device/inode pair: it names the
/// object the handle pins, never a pathname that may since have been
/// substituted.
#[derive(Debug, PartialEq, Eq)]
pub struct FileIdentity {
    /// The serial number of the volume holding the entry.
    pub volume_serial_number: u32,
    /// The volume-unique file index of the entry.
    pub file_index: u64,
}

#[repr(C)]
struct FileRenameInformationEx {
    flags: u32,
    root_directory: RawHandle,
    file_name_length: u32,
    file_name: [u16; 1],
}

#[repr(C)]
struct FileDispositionInformation {
    delete_file: u8,
}

/// `FILE_NAMES_INFORMATION`, the name-only directory enumeration layout.
#[repr(C)]
struct FileNamesInformation {
    next_entry_offset: u32,
    file_index: u32,
    file_name_length: u32,
    file_name: [u16; 1],
}

#[repr(C)]
#[derive(Default)]
struct FileTime {
    low: u32,
    high: u32,
}

/// `BY_HANDLE_FILE_INFORMATION`, the layout `GetFileInformationByHandle` fills.
/// Only the attributes, the volume serial number and the file index are read.
#[repr(C)]
#[derive(Default)]
struct ByHandleFileInformation {
    file_attributes: u32,
    creation_time: FileTime,
    last_access_time: FileTime,
    last_write_time: FileTime,
    volume_serial_number: u32,
    file_size_high: u32,
    file_size_low: u32,
    number_of_links: u32,
    file_index_high: u32,
    file_index_low: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileInformationByHandle(
        file: RawHandle,
        information: *mut ByHandleFileInformation,
    ) -> i32;

    fn GetFileInformationByHandleEx(
        file: RawHandle,
        class: i32,
        information: *mut c_void,
        information_size: u32,
    ) -> i32;

    fn DeviceIoControl(
        device: RawHandle,
        control_code: u32,
        in_buffer: *mut c_void,
        in_buffer_size: u32,
        out_buffer: *mut c_void,
        out_buffer_size: u32,
        bytes_returned: *mut u32,
        overlapped: *mut c_void,
    ) -> i32;
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtCreateFile(
        file_handle: *mut RawHandle,
        desired_access: u32,
        object_attributes: *mut ObjectAttributes,
        io_status_block: *mut IoStatusBlock,
        allocation_size: *mut i64,
        file_attributes: u32,
        share_access: u32,
        create_disposition: u32,
        create_options: u32,
        ea_buffer: *mut c_void,
        ea_length: u32,
    ) -> i32;

    fn NtSetInformationFile(
        file_handle: RawHandle,
        io_status_block: *mut IoStatusBlock,
        file_information: *mut c_void,
        length: u32,
        file_information_class: u32,
    ) -> i32;

    fn NtQueryDirectoryFile(
        file_handle: RawHandle,
        event: RawHandle,
        apc_routine: *mut c_void,
        apc_context: *mut c_void,
        io_status_block: *mut IoStatusBlock,
        file_information: *mut c_void,
        length: u32,
        file_information_class: u32,
        return_single_entry: u8,
        file_name: *mut UnicodeString,
        restart_scan: u8,
    ) -> i32;

    fn RtlNtStatusToDosError(status: i32) -> u32;
}

/// The access mask a retained directory handle is opened with: enough to read
/// its identity, to reach and create its children, to delete it, and — through
/// `FILE_WRITE_ATTRIBUTES` — to flush it.
#[must_use]
pub fn directory_access() -> u32 {
    FILE_LIST_DIRECTORY
        | FILE_ADD_FILE
        | FILE_ADD_SUBDIRECTORY
        | FILE_TRAVERSE
        | FILE_DELETE_CHILD
        | FILE_READ_ATTRIBUTES
        | FILE_WRITE_ATTRIBUTES
        | DELETE_ACCESS
        | SYNCHRONIZE_ACCESS
}

/// The access mask for retained directories used only to traverse, create, and
/// inspect descendants for an in-place user-file write.
///
/// Deliberately excludes directory listing, deletion, and attribute writes.
/// A newly created file is created with only write access, so an inheritable
/// write-only parent ACL is sufficient; partial-write cleanup opens a second
/// handle with delete access. No directory delete right is requested.
#[must_use]
pub fn write_directory_access() -> u32 {
    FILE_TRAVERSE
        | FILE_ADD_FILE
        | FILE_ADD_SUBDIRECTORY
        | FILE_READ_ATTRIBUTES
        | SYNCHRONIZE_ACCESS
}

/// The access mask a regular file is opened with for writing: enough to write
/// and append, to read its attributes, to delete it, and to flush it.
#[must_use]
pub fn writable_file_access() -> u32 {
    FILE_READ_DATA
        | FILE_WRITE_DATA
        | FILE_APPEND_DATA
        | FILE_READ_ATTRIBUTES
        | FILE_WRITE_ATTRIBUTES
        | DELETE_ACCESS
        | SYNCHRONIZE_ACCESS
}

/// The access mask a retained directory handle is opened with for a read-only
/// walk: enough to list and traverse its entries and read their attributes,
/// and to wait on the handle. A listable-but-not-writable directory is still
/// walkable, matching the Unix `O_RDONLY` open.
#[must_use]
pub fn readable_directory_access() -> u32 {
    FILE_LIST_DIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS
}

/// The access mask for replacing an existing regular file's contents without
/// reading it or deleting its directory entry.
///
/// Attribute reads support the held-kind check, and attribute writes preserve
/// ordinary flush/metadata behavior. In particular this requests neither
/// `FILE_READ_DATA` nor `DELETE`, so a write-only ACL remains sufficient.
#[must_use]
pub fn write_only_file_access() -> u32 {
    FILE_WRITE_DATA | FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES | SYNCHRONIZE_ACCESS
}

/// The access mask for a staged file that is written, flushed, renamed, and
/// deleted on failure, but never read through its staging handle.
///
/// This deliberately excludes `FILE_READ_DATA`: a directory ACL need not grant
/// read access merely to create and publish a new file.
#[must_use]
pub fn write_only_delete_file_access() -> u32 {
    write_only_file_access() | FILE_APPEND_DATA | DELETE_ACCESS
}

/// The access mask a retained directory handle is opened with by a writer that
/// only reaches and creates its children: enough to traverse the directory, to
/// add files to it, to read its attributes, and to wait on the handle.
///
/// Deliberately narrower than [`directory_access`]: it requests neither
/// `DELETE_ACCESS` nor `FILE_DELETE_CHILD`, and it does not request listing, so
/// a directory whose ACL grants write but not delete (or write but not list)
/// can still receive child opens. That matches the Unix search-only
/// `O_PATH`/`O_SEARCH` handle, and it is the access a writer that never deletes
/// or renames through the handle actually needs.
///
/// The name is deliberately writer-specific: a read-only child-open helper
/// requests no `FILE_ADD_FILE`, so its mask and this one must never be merged
/// into one function.
#[must_use]
pub fn writer_directory_access() -> u32 {
    FILE_ADD_FILE | FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS
}

/// The access mask a retained directory handle is opened with when it is only
/// used to reach its children: enough to traverse the directory, to read its
/// attributes, and to wait on the handle.
///
/// Deliberately narrower than [`directory_access`]: it requests no child
/// creation, deletion, or directory listing. Directories granted traversal,
/// attribute-read, and synchronization access can receive child opens even
/// without read/list or write permission.
#[must_use]
pub fn child_directory_access() -> u32 {
    FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS
}

/// The access mask a regular file is opened with for reading: enough to read
/// its bytes and attributes, and to wait on the handle.
#[must_use]
pub fn readable_file_access() -> u32 {
    FILE_READ_DATA | FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS
}

/// Open one directory by path, without following a final reparse point.
///
/// Pathname resolution is confined to handle acquisition; later operations are
/// handle-relative. `FILE_FLAG_OPEN_REPARSE_POINT` opens a junction or symlink
/// at the final component instead of traversing it, so it is observed and
/// refused rather than followed.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidInput`] for a path containing NUL, the operating
/// system's error when the path cannot be opened, and
/// [`io::ErrorKind::InvalidInput`] when the entry is a reparse point or is not
/// a directory.
pub fn open_directory_path(path: &Path) -> io::Result<File> {
    open_directory_path_with_access(path, directory_access())
}

/// Open one directory by path for a read-only walk, without following a final
/// reparse point.
///
/// Identical to [`open_directory_path`] except for the access mask: only
/// listing, traversal and attribute reads are requested, so a directory that is
/// listable but not writable is still walkable, matching the Unix `O_RDONLY`
/// open.
///
/// # Errors
///
/// As [`open_directory_path`].
pub fn open_directory_path_read(path: &Path) -> io::Result<File> {
    open_directory_path_with_access(path, readable_directory_access())
}

/// Open one directory for no-follow child creation and writes without requesting
/// listing, deletion, or directory-attribute-write access.
pub fn open_directory_path_for_writes(path: &Path) -> io::Result<File> {
    open_directory_path_with_access(path, write_directory_access())
}

/// Open one directory by path for creating child entries, without following a
/// final reparse point.
///
/// Identical to [`open_directory_path`] except for the access mask: it requests
/// only traversal, child creation and attribute reads, so a directory that is
/// writable but not deletable is still usable as a parent, matching the Unix
/// search-only `O_PATH`/`O_SEARCH` handle. A read-only child-open helper opens
/// with a different mask; keep the two names and masks distinct.
///
/// # Errors
///
/// As [`open_directory_path`].
pub fn open_directory_path_for_child_writes(path: &Path) -> io::Result<File> {
    open_directory_path_with_access(path, writer_directory_access())
}

/// Open one directory by path for child opens only, without following a final
/// reparse point or requesting child creation, listing, or deletion access.
///
/// # Errors
///
/// As [`open_directory_path`].
pub fn open_directory_path_for_children(path: &Path) -> io::Result<File> {
    open_directory_path_with_access(path, child_directory_access())
}

/// Open one path for attribute-only inspection, following a final symlink.
///
/// The handle requests neither `FILE_READ_DATA` nor `FILE_WRITE_DATA`, so a
/// caller can read the resolved object's identity and metadata without reading
/// or writing its bytes. It follows a final reparse point deliberately: this is
/// the admission handle for a reader whose contract is to follow a symlink leaf.
/// Share modes allow a concurrent rename or delete, so identity must be captured
/// from this handle, never from a later path lookup.
///
/// # Errors
///
/// The operating system's error when the path cannot be opened.
pub fn open_attributes_following(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS)
        .share_mode(FILE_SHARE_ALL)
        .open(path)
}

/// Open an authored directory for identity inspection, following its aliases.
///
/// Requests attributes only, without child-read, write or delete authority.
/// The original path namespace is preserved for callers matching publication.
///
/// # Errors
///
/// The operating system's error when opening or inspecting the path, or
/// [`io::ErrorKind::InvalidInput`] when the followed target is not a directory.
pub fn open_directory_attributes_following(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    let directory = std::fs::OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS)
        .share_mode(FILE_SHARE_ALL)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    ensure_followed_directory(&attributes(&directory)?)?;
    Ok(directory)
}

// This opener deliberately follows the authored root. Cloud-backed directories
// may retain a reparse attribute after opening; identity needs the directory
// kind, unlike no-follow publication, which continues to use `ensure_kind`.
fn ensure_followed_directory(information: &FileAttributes) -> io::Result<()> {
    if !information.is_directory() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "entry is not a directory",
        ));
    }
    Ok(())
}

/// Strips trailing `\` and `/` separators, keeping a bare root.
///
/// Works on the wide encoding rather than a lossy string so a path with
/// unpaired surrogates is not rewritten. A bare drive-relative name such as
/// `C:` is rewritten to the drive root `C:\`; that input is pathological and
/// the trim is net hardening, since an untrimmed trailing separator can defeat
/// the reparse-point refusal.
fn trailing_separators_trimmed(path: &Path) -> std::path::PathBuf {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    while wide.len() > 1 {
        match wide.last() {
            Some(&unit) if unit == u16::from(b'\\') || unit == u16::from(b'/') => {
                wide.pop();
            }
            _ => break,
        }
    }
    // A drive root such as `C:\` must keep its separator.
    if wide.last() == Some(&u16::from(b':')) {
        wide.push(u16::from(b'\\'));
    }
    std::path::PathBuf::from(std::ffi::OsString::from_wide(&wide))
}

/// Opens one directory by path with an explicit access mask.
///
/// Trailing separators are stripped before the open for every caller: a path
/// that ends in a separator resolves the final component differently, which can
/// defeat the reparse-point refusal. This mirrors the Unix arm's trim.
fn open_directory_path_with_access(path: &Path, access: u32) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;

    let trimmed = trailing_separators_trimmed(path);
    // std performs Windows verbatim long-path conversion without resolving the
    // final component. Keep OPEN_REPARSE_POINT and inspect the returned handle;
    // canonicalize would follow the very entry we must refuse.
    let directory = std::fs::OpenOptions::new()
        .access_mode(access)
        .share_mode(FILE_SHARE_ALL)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(trimmed)?;
    ensure_kind(&directory, true)?;
    Ok(directory)
}

/// Open an authored parent directory for child creation and replacement.
///
/// The caller-selected alias is resolved when this handle is acquired. Later
/// writes and cleanup stay relative to this handle rather than resolving the
/// alias again. The writer-only mask does not require delete-child authority
/// when the destination does not exist; replacement rights are checked by NT
/// only when an actual rename requires them.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidInput`] when the opened entry is not a plain
/// directory, and the operating system's error when the open or inspection
/// otherwise fails.
pub fn open_directory_path_for_writes_following(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;

    let trimmed = trailing_separators_trimmed(path);
    let directory = std::fs::OpenOptions::new()
        .access_mode(writer_directory_access())
        .share_mode(FILE_SHARE_ALL)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(trimmed)?;
    ensure_kind(&directory, true)?;
    Ok(directory)
}

/// Open or create one entry relative to a retained parent directory handle.
///
/// `name` is one component of `parent`'s namespace, never a path. The returned
/// flag is the [`FILE_CREATED`] status word, so a caller can tell a creation
/// from an open. A final reparse point is opened rather than traversed, so the
/// caller's [`ensure_kind`] observes it instead of following it.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidInput`] for a name that is not one safe component,
/// and the operating system's error — including
/// [`io::ErrorKind::AlreadyExists`] for [`FILE_CREATE`] on a taken name — when
/// the operation fails.
pub fn open_relative(
    parent: &File,
    name: &OsStr,
    access: u32,
    disposition: u32,
    options: u32,
    attributes: u32,
) -> io::Result<(File, usize)> {
    let mut wide = wide_component(name)?;
    let byte_length = wide.len() * size_of::<u16>();
    let mut unicode = UnicodeString {
        length: byte_length as u16,
        maximum_length: byte_length as u16,
        buffer: wide.as_mut_ptr(),
    };
    let mut object_attributes = ObjectAttributes {
        length: size_of::<ObjectAttributes>() as u32,
        root_directory: parent.as_raw_handle(),
        object_name: &mut unicode,
        attributes: OBJ_CASE_INSENSITIVE,
        security_descriptor: ptr::null_mut(),
        security_quality_of_service: ptr::null_mut(),
    };
    let mut status_block = IoStatusBlock {
        status_or_pointer: 0,
        information: 0,
    };
    let mut handle = ptr::null_mut();
    // SAFETY: all pointers describe live, correctly sized buffers for this call;
    // the returned handle is transferred into `File` exactly once on success.
    let status = unsafe {
        NtCreateFile(
            &mut handle,
            access,
            &mut object_attributes,
            &mut status_block,
            ptr::null_mut(),
            attributes,
            FILE_SHARE_ALL,
            disposition,
            options | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT,
            ptr::null_mut(),
            0,
        )
    };
    if status < 0 {
        return Err(error_from_status(status));
    }
    // SAFETY: successful NtCreateFile returned one owned handle.
    let file = unsafe { File::from_raw_handle(handle) };
    Ok((file, status_block.information))
}

fn append_directory_batch(
    storage: &[usize],
    used: usize,
    names: &mut Vec<OsString>,
) -> io::Result<()> {
    if used > size_of_val(storage) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Windows directory enumeration exceeded its output buffer",
        ));
    }
    let base = storage.as_ptr().cast::<u8>();
    let mut offset = 0_usize;
    while offset < used {
        let header_size = offset_of!(FileNamesInformation, file_name);
        if !offset.is_multiple_of(align_of::<FileNamesInformation>()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Windows directory enumeration returned an unaligned entry",
            ));
        }
        let remaining = used - offset;
        if remaining < header_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Windows directory enumeration returned a truncated fixed header",
            ));
        }
        // SAFETY: the fixed header is aligned and wholly inside the validated
        // batch. Keep the entry as a raw pointer so field access never creates
        // a reference outside that validated region.
        let entry = unsafe { base.add(offset).cast::<FileNamesInformation>() };
        let next = unsafe { (*entry).next_entry_offset as usize };
        let record_span = if next == 0 {
            remaining
        } else {
            if next < header_size || next > remaining {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Windows directory enumeration returned an invalid offset",
                ));
            }
            next
        };
        let name_bytes = unsafe { (*entry).file_name_length as usize };
        if !name_bytes.is_multiple_of(size_of::<u16>()) || name_bytes > record_span - header_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Windows directory enumeration returned an invalid name",
            ));
        }
        // SAFETY: the complete fixed header is valid and the flexible tail is
        // UTF-16 aligned and bounded by this record, before any following record.
        let wide = unsafe {
            std::slice::from_raw_parts(
                ptr::addr_of!((*entry).file_name).cast::<u16>(),
                name_bytes / size_of::<u16>(),
            )
        };
        let name = OsString::from_wide(wide);
        if name != OsStr::new(".") && name != OsStr::new("..") {
            names.push(name);
        }
        offset += record_span;
    }
    Ok(())
}

/// Enumerate sorted names from a retained directory handle without reopening a
/// pathname. Every batch is validated before its flexible UTF-16 tail is read.
pub fn directory_names(directory: &File) -> io::Result<Vec<OsString>> {
    let mut storage = vec![0_usize; 8192];
    let mut names = Vec::new();
    let mut restart_scan = 1;
    loop {
        let mut status_block = IoStatusBlock {
            status_or_pointer: 0,
            information: 0,
        };
        // SAFETY: the aligned output buffer is writable for the supplied byte
        // length, all optional pointers are null, and the retained directory
        // handle was opened for synchronous enumeration.
        let status = unsafe {
            NtQueryDirectoryFile(
                directory.as_raw_handle(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut status_block,
                storage.as_mut_ptr().cast(),
                (storage.len() * size_of::<usize>()) as u32,
                FILE_NAMES_INFORMATION_CLASS,
                0,
                ptr::null_mut(),
                restart_scan,
            )
        };
        restart_scan = 0;
        if status == STATUS_NO_MORE_FILES {
            break;
        }
        if status < 0 {
            return Err(error_from_status(status));
        }
        append_directory_batch(&storage, status_block.information, &mut names)?;
    }
    names.sort();
    Ok(names)
}

/// Atomically install `entry` under `parent` as `name`, only if absent.
///
/// The rename is expressed entirely against retained handles: the source is the
/// object `entry` pins and the destination directory is `parent`, so neither
/// side resolves a name and a substituted component cannot redirect the
/// install. `ReplaceIfExists` is zero, so an existing destination fails rather
/// than being replaced.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidInput`] for a name that is not one safe component,
/// [`io::ErrorKind::AlreadyExists`] when the destination name is taken, and the
/// operating system's error otherwise.
pub fn rename_no_replace(entry: &File, parent: &File, name: &OsStr) -> io::Result<()> {
    rename_with_flags(entry, parent, name, 0)
}

/// Atomically replace the destination name with the entry a retained handle
/// pins, for callers that publish a leaf in place.
///
/// `FileRenameInformationEx` carries both `FILE_RENAME_REPLACE_IF_EXISTS` and
/// `FILE_RENAME_POSIX_SEMANTICS`: the latter preserves replacement availability
/// while a reader holds the old destination with delete sharing. A filesystem
/// that rejects class 65 with a recognized unsupported-class status falls back
/// to class 10 replacement without the open-destination guarantee.
///
/// # Errors
///
/// As [`rename_no_replace`], except that a taken destination name is replaced
/// rather than reported.
pub fn rename_replace(entry: &File, parent: &File, name: &OsStr) -> io::Result<()> {
    rename_with_flags(
        entry,
        parent,
        name,
        FILE_RENAME_REPLACE_IF_EXISTS | FILE_RENAME_POSIX_SEMANTICS,
    )
}

/// Classic renames use class 10; only POSIX semantics require class 65.
fn rename_information_class(flags: u32) -> u32 {
    if flags & FILE_RENAME_POSIX_SEMANTICS == 0 {
        FILE_RENAME_INFORMATION_CLASS
    } else {
        FILE_RENAME_INFORMATION_EX_CLASS
    }
}

/// Fall back only when the filesystem rejects the Ex information class itself.
/// A sharing violation or any other real rename failure must remain visible.
fn should_fallback_to_classic_replace(flags: u32, status: i32) -> bool {
    flags == FILE_RENAME_REPLACE_IF_EXISTS | FILE_RENAME_POSIX_SEMANTICS
        && matches!(
            status,
            STATUS_NOT_IMPLEMENTED
                | STATUS_INVALID_INFO_CLASS
                | STATUS_INVALID_PARAMETER
                | STATUS_INVALID_DEVICE_REQUEST
                | STATUS_NOT_SUPPORTED
        )
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static FORCED_UNSUPPORTED_RENAME_CLASS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Force Ex renames on this thread to report an unsupported class before any
/// effect, returning the operation's result and number of forced Ex refusals.
/// The previous injection state is restored even if the operation unwinds.
#[cfg(feature = "test-util")]
pub fn with_unsupported_rename_class<T>(operation: impl FnOnce() -> T) -> (T, usize) {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED_UNSUPPORTED_RENAME_CLASS.with(|state| state.set(self.0));
        }
    }
    let _restore = Restore(FORCED_UNSUPPORTED_RENAME_CLASS.with(|state| state.replace(Some(0))));
    let result = operation();
    let calls = FORCED_UNSUPPORTED_RENAME_CLASS.with(|state| state.get().unwrap_or(0));
    (result, calls)
}

/// The shared `NtSetInformationFile` body. Class 10's first byte is a Boolean
/// `ReplaceIfExists`; class 65 instead defines the flags word needed for POSIX
/// replacement. The layouts are otherwise identical for this buffer.
fn rename_with_flags(entry: &File, parent: &File, name: &OsStr, flags: u32) -> io::Result<()> {
    rename_with_flags_using(
        parent,
        name,
        flags,
        |status_block, information, length, class| {
            #[cfg(any(test, feature = "test-util"))]
            if class == FILE_RENAME_INFORMATION_EX_CLASS
                && FORCED_UNSUPPORTED_RENAME_CLASS.with(|state| {
                    if let Some(calls) = state.get() {
                        state.set(Some(calls + 1));
                        true
                    } else {
                        false
                    }
                })
            {
                return STATUS_INVALID_INFO_CLASS;
            }
            // SAFETY: rename_with_flags_using supplies a live, aligned, initialized
            // rename buffer and status block for this synchronous call.
            unsafe {
                NtSetInformationFile(
                    entry.as_raw_handle(),
                    status_block,
                    information,
                    length,
                    class,
                )
            }
        },
    )
}

/// Keep retry sequencing shared with tests that force an unsupported Ex class
/// before any filesystem effect. The callback consumes the live buffer in place.
fn rename_with_flags_using(
    parent: &File,
    name: &OsStr,
    flags: u32,
    mut set_information: impl FnMut(&mut IoStatusBlock, *mut c_void, u32, u32) -> i32,
) -> io::Result<()> {
    let wide = wide_component(name)?;
    let name_offset = offset_of!(FileRenameInformationEx, file_name);
    let information_length = name_offset + wide.len() * size_of::<u16>();
    let word_count = information_length.div_ceil(size_of::<usize>());
    let mut storage = vec![0_usize; word_count];
    let information = storage.as_mut_ptr().cast::<FileRenameInformationEx>();
    // SAFETY: `storage` is pointer-aligned and sized through the flexible UTF-16
    // tail; every initialized field is consumed synchronously by the syscall.
    unsafe {
        (*information).flags = flags;
        (*information).root_directory = parent.as_raw_handle();
        (*information).file_name_length = (wide.len() * size_of::<u16>()) as u32;
        ptr::copy_nonoverlapping(
            wide.as_ptr(),
            ptr::addr_of_mut!((*information).file_name).cast::<u16>(),
            wide.len(),
        );
    }
    let mut status_block = IoStatusBlock {
        status_or_pointer: 0,
        information: 0,
    };
    let mut status = set_information(
        &mut status_block,
        information.cast(),
        information_length as u32,
        rename_information_class(flags),
    );
    if should_fallback_to_classic_replace(flags, status) {
        // SAFETY: class 10 reads only the Boolean replacement byte. Clear POSIX
        // so the fallback never asks class 10 to interpret an Ex-only flag.
        unsafe { (*information).flags = FILE_RENAME_REPLACE_IF_EXISTS };
        status_block = IoStatusBlock {
            status_or_pointer: 0,
            information: 0,
        };
        status = set_information(
            &mut status_block,
            information.cast(),
            information_length as u32,
            FILE_RENAME_INFORMATION_CLASS,
        );
    }
    if status < 0 {
        Err(error_from_status(status))
    } else {
        Ok(())
    }
}

/// Set the delete disposition on the entry a retained handle pins.
///
/// No name is resolved, so this removes exactly the object the caller holds and
/// never a successor that took its name. A directory must already be empty.
///
/// # Errors
///
/// The operating system's error, including a not-empty directory.
pub fn delete(entry: &File) -> io::Result<()> {
    let mut information = FileDispositionInformation { delete_file: 1 };
    let mut status_block = IoStatusBlock {
        status_or_pointer: 0,
        information: 0,
    };
    // SAFETY: both structures are live and correctly sized for the call.
    let status = unsafe {
        NtSetInformationFile(
            entry.as_raw_handle(),
            &mut status_block,
            ptr::from_mut(&mut information).cast(),
            size_of::<FileDispositionInformation>() as u32,
            FILE_DISPOSITION_INFORMATION_CLASS,
        )
    };
    if status < 0 {
        Err(error_from_status(status))
    } else {
        Ok(())
    }
}

/// The attributes and reparse tag of the entry a retained handle pins.
///
/// # Errors
///
/// The operating system's error when the handle cannot be inspected.
pub fn attributes(entry: &File) -> io::Result<FileAttributes> {
    let mut information = FileAttributes {
        file_attributes: 0,
        reparse_tag: 0,
    };
    // SAFETY: `information` is live and its exact size is supplied.
    let result = unsafe {
        GetFileInformationByHandleEx(
            entry.as_raw_handle(),
            FILE_ATTRIBUTE_TAG_INFO_CLASS,
            ptr::from_mut(&mut information).cast(),
            size_of::<FileAttributes>() as u32,
        )
    };
    if result == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(information)
    }
}

/// The raw `REPARSE_DATA_BUFFER` of the entry a retained handle pins.
///
/// The handle must have been opened with `FILE_OPEN_REPARSE_POINT` (as
/// [`open_relative`] does), so the data read is the entry's own rather than a
/// followed target's. The read is bounded by `MAXIMUM_REPARSE_DATA_BUFFER_SIZE`.
///
/// # Errors
///
/// The operating system's error, including `ERROR_NOT_A_REPARSE_POINT` for an
/// entry that is not one.
pub fn reparse_data(entry: &File) -> io::Result<Vec<u8>> {
    let mut buffer = vec![0_u8; MAXIMUM_REPARSE_DATA_BUFFER_SIZE];
    let mut returned = 0_u32;
    // SAFETY: the retained handle outlives the call; the output buffer is live
    // and its exact length is supplied; no input buffer or overlapped
    // structure is used, and the handle was opened for synchronous I/O.
    let result = unsafe {
        DeviceIoControl(
            entry.as_raw_handle(),
            FSCTL_GET_REPARSE_POINT,
            ptr::null_mut(),
            0,
            buffer.as_mut_ptr().cast(),
            buffer.len() as u32,
            &mut returned,
            ptr::null_mut(),
        )
    };
    if result == 0 {
        return Err(io::Error::last_os_error());
    }
    buffer.truncate((returned as usize).min(MAXIMUM_REPARSE_DATA_BUFFER_SIZE));
    Ok(buffer)
}

/// Require the entry a retained handle pins to be a plain directory or a plain
/// regular file, refusing a reparse point either way.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidInput`] when the kind is wrong or the entry is a
/// reparse point, and the operating system's error when it cannot be inspected.
pub fn ensure_kind(entry: &File, is_directory: bool) -> io::Result<()> {
    let information = attributes(entry)?;
    if information.is_reparse_point() || information.is_directory() != is_directory {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            if is_directory {
                "entry is a reparse point or not a directory"
            } else {
                "entry is a reparse point or not a regular file"
            },
        ));
    }
    Ok(())
}

/// The stable filesystem identity of the entry a retained handle pins.
///
/// # Errors
///
/// The operating system's error when the handle cannot be inspected.
pub fn file_identity(entry: &File) -> io::Result<FileIdentity> {
    let mut information = ByHandleFileInformation::default();
    // SAFETY: `ByHandleFileInformation` has the exact
    // `BY_HANDLE_FILE_INFORMATION` ABI layout; the retained handle and the
    // fixed-size output buffer remain live for the call.
    let result = unsafe {
        GetFileInformationByHandle(entry.as_raw_handle(), ptr::from_mut(&mut information))
    };
    if result == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(FileIdentity {
        volume_serial_number: information.volume_serial_number,
        file_index: (u64::from(information.file_index_high) << 32)
            | u64::from(information.file_index_low),
    })
}

/// One NT status as the Win32 error the rest of the process expects.
fn error_from_status(status: i32) -> io::Error {
    // SAFETY: conversion has no preconditions and does not retain arguments.
    let code = unsafe { RtlNtStatusToDosError(status) };
    io::Error::from_raw_os_error(code as i32)
}

/// One checked component of a parent's namespace, as UTF-16.
///
/// Path separators, the alternate-data-stream separator, and the `.`/`..`
/// components are refused here rather than reinterpreted by the kernel.
fn wide_component(name: &OsStr) -> io::Result<Vec<u16>> {
    let wide = name.encode_wide().collect::<Vec<_>>();
    if wide.is_empty()
        || wide.contains(&0)
        || wide.contains(&(b'\\' as u16))
        || wide.contains(&(b'/' as u16))
        || wide.contains(&(b':' as u16))
        || wide == [u16::from(b'.')]
        || wide == [u16::from(b'.'), u16::from(b'.')]
        || wide.len().saturating_mul(size_of::<u16>()) > u16::MAX as usize
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "entry name is not a safe Windows relative name",
        ));
    }
    Ok(wide)
}

#[cfg(test)]
mod tests {
    use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
    use std::path::PathBuf;
    use std::process::Command;

    use super::*;
    use aiperf_test_support::windows_acl::{
        TraverseOnlyImpersonation, assert_acl_only_user, grant_acl, set_acl,
    };

    #[test]
    fn following_directory_identity_accepts_cloud_attributes_but_not_files() {
        for reparse in [0, FILE_ATTRIBUTE_REPARSE_POINT] {
            let directory = FileAttributes {
                file_attributes: FILE_ATTRIBUTE_DIRECTORY | reparse,
                reparse_tag: 0,
            };
            assert!(ensure_followed_directory(&directory).is_ok());
            let file = FileAttributes {
                file_attributes: reparse,
                reparse_tag: 0,
            };
            assert_eq!(
                ensure_followed_directory(&file).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }

    fn synthetic_directory_batch(used: usize) -> Vec<usize> {
        vec![0; used.div_ceil(size_of::<usize>())]
    }

    fn write_synthetic_record(
        storage: &mut [usize],
        offset: usize,
        next: u32,
        name_bytes: u32,
        name: &[u16],
    ) {
        let byte_length = size_of_val(storage);
        // SAFETY: the initialized usize allocation is writable for its full byte
        // length, and the byte view does not outlive the exclusive storage borrow.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), byte_length)
        };
        bytes[offset..offset + 4].copy_from_slice(&next.to_ne_bytes());
        bytes[offset + 8..offset + 12].copy_from_slice(&name_bytes.to_ne_bytes());
        for (index, unit) in name.iter().enumerate() {
            let start = offset + offset_of!(FileNamesInformation, file_name) + index * 2;
            bytes[start..start + 2].copy_from_slice(&unit.to_ne_bytes());
        }
    }

    fn parse_synthetic_batch(storage: &[usize], used: usize) -> io::Result<Vec<OsString>> {
        let mut names = Vec::new();
        append_directory_batch(storage, used, &mut names)?;
        Ok(names)
    }

    #[test]
    fn directory_batch_rejects_used_beyond_storage() {
        // A zeroed final record would otherwise parse, so only the capacity
        // guard can reject this over-reported byte count.
        let storage = synthetic_directory_batch(2 * size_of::<usize>());
        assert_eq!(
            parse_synthetic_batch(&storage, size_of_val(storage.as_slice()) + 1)
                .expect_err("the NT-reported byte count must fit the output allocation")
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn directory_batch_accepts_a_final_one_character_record() {
        let header_size = offset_of!(FileNamesInformation, file_name);
        let used = header_size + size_of::<u16>();
        assert_eq!(used, 14);
        let mut storage = synthetic_directory_batch(used);
        write_synthetic_record(&mut storage, 0, 0, 2, &[u16::from(b'x')]);
        assert_eq!(
            parse_synthetic_batch(&storage, used).expect("valid final record"),
            [OsString::from("x")]
        );
    }

    #[test]
    fn directory_batch_accepts_multiple_records_and_padding() {
        let header_size = offset_of!(FileNamesInformation, file_name);
        let second = 16;
        let used = 34;
        assert_eq!(header_size, 12);
        let mut storage = synthetic_directory_batch(used);
        // Two bytes of padding follow the first one-character name; four follow
        // the final name. Neither padding region belongs to the UTF-16 tail.
        write_synthetic_record(&mut storage, 0, second as u32, 2, &[u16::from(b'a')]);
        write_synthetic_record(&mut storage, second, 0, 2, &[u16::from(b'b')]);
        assert_eq!(
            parse_synthetic_batch(&storage, used).expect("valid padded records"),
            [OsString::from("a"), OsString::from("b")]
        );
    }

    #[test]
    fn directory_batch_rejects_a_name_overlapping_the_next_record() {
        let second = 20;
        let used = 34;
        let mut storage = synthetic_directory_batch(used);
        // The first record spans 20 bytes, leaving eight name bytes after its
        // 12-byte header. A 14-byte name would consume the following header even
        // though it fits in the 34-byte batch's remaining storage.
        write_synthetic_record(&mut storage, 0, second as u32, 14, &[0x4141; 7]);
        write_synthetic_record(&mut storage, second, 0, 2, &[u16::from(b'b')]);
        assert_eq!(
            parse_synthetic_batch(&storage, used)
                .expect_err("record overlap must be rejected")
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn directory_batch_rejects_offset_underflow_and_truncation() {
        let header_size = offset_of!(FileNamesInformation, file_name);
        let mut storage = synthetic_directory_batch(header_size);
        write_synthetic_record(&mut storage, 0, 8, 0, &[]);
        assert_eq!(
            parse_synthetic_batch(&storage, header_size)
                .expect_err("an offset below the fixed header must be rejected")
                .kind(),
            io::ErrorKind::InvalidData
        );

        let mut beyond = synthetic_directory_batch(header_size);
        write_synthetic_record(&mut beyond, 0, (header_size + 4) as u32, 0, &[]);
        assert_eq!(
            parse_synthetic_batch(&beyond, header_size)
                .expect_err("an offset beyond the remaining batch must be rejected")
                .kind(),
            io::ErrorKind::InvalidData
        );

        let truncated = synthetic_directory_batch(header_size - 1);
        assert_eq!(
            parse_synthetic_batch(&truncated, header_size - 1)
                .expect_err("a truncated fixed header must be rejected")
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn directory_batch_rejects_unaligned_records_and_odd_name_lengths() {
        let header_size = offset_of!(FileNamesInformation, file_name);
        let second = header_size + size_of::<u16>();
        let used = second * 2;
        let mut storage = synthetic_directory_batch(used);
        write_synthetic_record(&mut storage, 0, second as u32, 2, &[u16::from(b'a')]);
        write_synthetic_record(&mut storage, second, 0, 2, &[u16::from(b'b')]);
        assert_eq!(
            parse_synthetic_batch(&storage, used)
                .expect_err("an unaligned following record must be rejected")
                .kind(),
            io::ErrorKind::InvalidData
        );

        let used = header_size + 2 * size_of::<u16>();
        let mut storage = synthetic_directory_batch(used);
        write_synthetic_record(&mut storage, 0, 0, 3, &[u16::from(b'x'), 0]);
        assert_eq!(
            parse_synthetic_batch(&storage, used)
                .expect_err("a UTF-16 name must contain whole code units")
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn directory_names_stay_on_the_retained_directory_after_a_junction_swap() {
        let temporary = tempfile::tempdir().expect("temporary directory");
        let live = temporary.path().join("live");
        let original = temporary.path().join("original");
        let outside = temporary.path().join("outside");
        std::fs::create_dir(&live).expect("live directory");
        std::fs::create_dir(&outside).expect("outside directory");
        std::fs::write(live.join("inside.txt"), b"inside").expect("inside sentinel");
        std::fs::write(outside.join("outside.txt"), b"outside").expect("outside sentinel");
        let retained = open_directory_path_read(&live).expect("retain original directory");
        std::fs::rename(&live, &original).expect("move original directory aside");
        let result = Command::new("cmd.exe")
            .args(["/D", "/C", "mklink", "/J"])
            .arg(&live)
            .arg(&outside)
            .output()
            .expect("create replacement junction");
        assert!(
            result.status.success(),
            "junction creation failed: {result:?}"
        );
        assert!(
            open_directory_path_read(&live).is_err(),
            "the replacement junction must not be followed"
        );
        assert_eq!(
            directory_names(&retained).expect("enumerate retained original"),
            [OsString::from("inside.txt")]
        );
        assert_eq!(
            std::fs::read(outside.join("outside.txt")).expect("outside sentinel"),
            b"outside"
        );
    }

    /// The writer child-open mask must never request delete rights: NT checks
    /// the requested mask against the DACL at open time, so a `DELETE_ACCESS`
    /// or `FILE_DELETE_CHILD` bit that a write-only directory withholds would
    /// fail the open even though the writer never deletes through the handle.
    #[test]
    fn writer_directory_access_requests_no_delete_rights() {
        let access = writer_directory_access();
        assert_eq!(access & DELETE_ACCESS, 0);
        assert_eq!(access & FILE_DELETE_CHILD, 0);
        assert_eq!(access & FILE_ADD_FILE, FILE_ADD_FILE);
        assert_eq!(access & FILE_TRAVERSE, FILE_TRAVERSE);
        assert_eq!(access & FILE_READ_ATTRIBUTES, FILE_READ_ATTRIBUTES);
        assert_eq!(access & SYNCHRONIZE_ACCESS, SYNCHRONIZE_ACCESS);
    }

    #[test]
    fn child_directory_access_requests_no_write_list_or_delete_rights() {
        let access = child_directory_access();
        assert_eq!(access & FILE_ADD_FILE, 0);
        assert_eq!(access & FILE_LIST_DIRECTORY, 0);
        assert_eq!(access & DELETE_ACCESS, 0);
        assert_eq!(access & FILE_DELETE_CHILD, 0);
        assert_eq!(access & FILE_TRAVERSE, FILE_TRAVERSE);
        assert_eq!(access & FILE_READ_ATTRIBUTES, FILE_READ_ATTRIBUTES);
        assert_eq!(access & SYNCHRONIZE_ACCESS, SYNCHRONIZE_ACCESS);
    }

    struct AclRestoreGuard {
        user: String,
        paths: Vec<PathBuf>,
    }

    impl AclRestoreGuard {
        fn new(user: &str, paths: impl IntoIterator<Item = PathBuf>) -> Self {
            Self {
                user: user.to_owned(),
                paths: paths.into_iter().collect(),
            }
        }
    }

    fn for_each_acl_restore_path(paths: &[PathBuf], mut restore: impl FnMut(&Path)) {
        for path in paths {
            // A failed first publication may never create its destination.
            // Only NotFound skips restoration; other inspection errors still
            // dispatch the guard's best-effort ACL restoration callback.
            if std::fs::symlink_metadata(path)
                .is_err_and(|error| error.kind() == io::ErrorKind::NotFound)
            {
                continue;
            }
            restore(path);
        }
    }

    impl Drop for AclRestoreGuard {
        fn drop(&mut self) {
            // Callers supply parents before children so restricted parent DACLs
            // cannot block the child ACL operations during unwind. Restoration
            // failures remain best-effort to avoid a double panic during unwind.
            for_each_acl_restore_path(&self.paths, |path| {
                let _ = std::panic::catch_unwind(|| set_acl(path, &self.user, "F"));
            });
        }
    }

    #[test]
    fn read_traverse_only_acl_allows_child_file_open_without_create_access() {
        let identity = Command::new("whoami")
            .output()
            .expect("read Windows identity");
        assert!(identity.status.success(), "whoami failed");
        let user = String::from_utf8(identity.stdout)
            .expect("Windows identity is UTF-8")
            .trim()
            .to_owned();
        assert!(!user.is_empty(), "whoami returned an empty identity");
        let fixture = tempfile::tempdir().unwrap();
        let content = fixture.path().join("content");
        let nested = content.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        let media = nested.join("media.bin");
        std::fs::write(&media, b"traverse-only").unwrap();
        let _restore =
            AclRestoreGuard::new(&user, [content.clone(), nested.clone(), media.clone()]);
        // Match readable_file_access exactly; ordinary File::open requests more rights.
        // Restrict children before parents so later ACL operations can still
        // traverse and inspect the unmodified parent directories.
        set_acl(&media, &user, "RD,RA,S");
        // X/RA/S grant exactly traversal, attribute reads, and synchronization:
        // no WD/create, RD/list, DC/delete-child, or DE/delete permission.
        set_acl(&nested, &user, "X,RA,S");
        set_acl(&content, &user, "X,RA,S");
        assert_acl_only_user(&content, &user);
        assert_acl_only_user(&nested, &user);
        let _impersonation = TraverseOnlyImpersonation::new().unwrap();
        // Probe the denied rights at the native open boundary. Win32 wildcard
        // enumeration can otherwise return an empty ReadDir without an error.
        assert_eq!(
            open_directory_path_read(&content).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            open_directory_path_read(&nested).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            open_directory_path_for_child_writes(&content)
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            open_directory_path_with_access(
                &content,
                FILE_ADD_SUBDIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS,
            )
            .unwrap_err()
            .kind(),
            std::io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            std::fs::File::create(content.join("must-not-create"))
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::PermissionDenied
        );

        let root = open_directory_path_for_children(&content).unwrap();
        let held =
            crate::fsio::artifact_file::open_directory_at_for_children(&root, "nested").unwrap();
        let mut file =
            crate::fsio::artifact_file::open_regular_file_at(&held, "media.bin").unwrap();
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"traverse-only");
        drop(file);
        drop(held);
        drop(root);
    }

    #[test]
    fn acl_restore_guard_restores_native_access_during_unwind() {
        let identity = Command::new("whoami")
            .output()
            .expect("read Windows identity");
        assert!(identity.status.success(), "whoami failed");
        let user = String::from_utf8(identity.stdout)
            .expect("Windows identity is UTF-8")
            .trim()
            .to_owned();
        assert!(!user.is_empty(), "whoami returned an empty identity");
        let fixture = tempfile::tempdir().unwrap();
        let content = fixture.path().join("content");
        let nested = content.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        let media = nested.join("media.bin");
        let unpublished = nested.join("inputs.json");
        std::fs::write(&media, b"before-unwind").unwrap();
        let _impersonation = TraverseOnlyImpersonation::new().unwrap();

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _restore = AclRestoreGuard::new(
                &user,
                [
                    content.clone(),
                    nested.clone(),
                    media.clone(),
                    unpublished.clone(),
                ],
            );
            set_acl(&media, &user, "RD,RA,S");
            set_acl(&nested, &user, "X,RA,S");
            set_acl(&content, &user, "X,RA,S");
            for path in [&content, &nested] {
                assert_eq!(
                    open_directory_path_read(path).unwrap_err().kind(),
                    std::io::ErrorKind::PermissionDenied
                );
            }
            assert_eq!(
                std::fs::File::create(&media).unwrap_err().kind(),
                std::io::ErrorKind::PermissionDenied
            );
            panic!("induce ACL restore guard unwind");
        }));
        let panic = panicked.expect_err("the cleanup probe must unwind");
        assert_eq!(
            panic.downcast_ref::<&str>(),
            Some(&"induce ACL restore guard unwind")
        );

        for path in [&content, &nested] {
            open_directory_path_read(path).expect("list access restored after unwind");
            open_directory_path_for_child_writes(path)
                .expect("add-file access restored after unwind");
            open_directory_path_with_access(
                path,
                FILE_ADD_SUBDIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS,
            )
            .expect("add-subdirectory access restored after unwind");
        }
        std::fs::write(&media, b"after-unwind").expect("file write access restored after unwind");
        assert_eq!(std::fs::read(&media).unwrap(), b"after-unwind");
        // Observe dispatch, not just the absent file: the guard intentionally
        // catches icacls panics, so absence alone cannot prove it skipped reset.
        let mut attempted = Vec::new();
        for_each_acl_restore_path(
            &[
                content.clone(),
                nested.clone(),
                media.clone(),
                unpublished.clone(),
            ],
            |path| attempted.push(path.to_path_buf()),
        );
        assert_eq!(attempted, [content, nested, media]);
        assert_eq!(
            std::fs::symlink_metadata(&unpublished).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        fixture
            .close()
            .expect("restored ACLs permit recursive fixture removal");
    }

    #[test]
    fn staging_file_access_excludes_read_data() {
        assert_eq!(write_only_delete_file_access() & FILE_READ_DATA, 0);
        assert_eq!(
            writable_file_access(),
            write_only_delete_file_access() | FILE_READ_DATA
        );
    }

    fn assert_staged_file_acl_denies_read(parent: &File) {
        let name = OsStr::new(".read-required.partial");
        // NT grants the creator's requested handle access on FILE_CREATE; the
        // inherited DACL governs subsequent opens, not that creation handle.
        // Close a writer-only creation before probing the resulting file ACL.
        let (created, information) = open_relative(
            parent,
            name,
            write_only_delete_file_access(),
            FILE_CREATE,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .unwrap();
        assert_eq!(information, FILE_CREATED);
        ensure_kind(&created, false).unwrap();
        drop(created);
        assert_eq!(
            open_relative(
                parent,
                name,
                writable_file_access(),
                FILE_OPEN,
                FILE_NON_DIRECTORY_FILE,
                FILE_ATTRIBUTE_NORMAL,
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::PermissionDenied,
            "the inherited staging ACL must deny the read-data reopen"
        );
        let (mut staged, _) = open_relative(
            parent,
            name,
            write_only_delete_file_access(),
            FILE_OPEN,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .expect("the same staging ACL must admit the writer-only reopen");
        ensure_kind(&staged, false).unwrap();
        staged.write_all(b"ACL probe").unwrap();
        staged.sync_all().unwrap();
        assert_eq!(
            staged.read(&mut [0_u8; 1]).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied,
            "the writer-only handle must not permit data reads"
        );
        delete(&staged).unwrap();
    }

    /// A first publish has no destination to replace, so demanding delete-child
    /// authority when the parent is opened would reject an otherwise valid run.
    #[test]
    fn first_publish_does_not_require_delete_child_access() {
        let identity = Command::new("whoami")
            .output()
            .expect("read Windows identity");
        assert!(identity.status.success(), "whoami failed");
        let user = String::from_utf8(identity.stdout)
            .expect("Windows identity is UTF-8")
            .trim()
            .to_owned();
        assert!(!user.is_empty(), "whoami returned an empty identity");
        let fixture = tempfile::tempdir().unwrap();
        let content = fixture.path().join("content");
        std::fs::create_dir(&content).unwrap();
        let destination = content.join("inputs.json");
        let restore = AclRestoreGuard::new(&user, [content.clone(), destination.clone()]);

        set_acl(&content, &user, "WD,X,RA,S");
        grant_acl(&content, &user, "IO)(OI)(WD,AD,WA,RA,DE,S", false);
        assert_acl_only_user(&content, &user);
        let impersonation = TraverseOnlyImpersonation::new().unwrap();
        assert_eq!(
            open_directory_path_with_access(
                &content,
                writer_directory_access() | FILE_DELETE_CHILD,
            )
            .unwrap_err()
            .kind(),
            std::io::ErrorKind::PermissionDenied,
            "this fixture deliberately withholds delete-child authority"
        );

        let parent = open_directory_path_for_writes_following(&content).unwrap();
        assert_staged_file_acl_denies_read(&parent);
        let (mut staged, created) = open_relative(
            &parent,
            OsStr::new(".inputs.json.test.partial"),
            write_only_delete_file_access(),
            FILE_CREATE,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .unwrap();
        assert_eq!(created, FILE_CREATED);
        ensure_kind(&staged, false).unwrap();
        staged.write_all(b"first complete document").unwrap();
        staged.sync_all().unwrap();
        rename_replace(&staged, &parent, OsStr::new("inputs.json")).unwrap();
        drop(staged);
        drop(parent);
        drop(restore);
        drop(impersonation);

        let read_parent = open_directory_path_for_children(&content).unwrap();
        let mut published =
            crate::fsio::artifact_file::open_regular_file_at(&read_parent, "inputs.json").unwrap();
        let mut bytes = Vec::new();
        published.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"first complete document");
    }

    /// Atomic child replacement needs only writer rights and FILE_DELETE_CHILD
    /// on the parent. The destination itself need not be readable or deletable:
    /// the retained parent supplies the replacement authority.
    #[test]
    fn restricted_write_only_acl_allows_atomic_child_replacement() {
        let identity = Command::new("whoami")
            .output()
            .expect("read Windows identity");
        assert!(identity.status.success(), "whoami failed");
        let user = String::from_utf8(identity.stdout)
            .expect("Windows identity is UTF-8")
            .trim()
            .to_owned();
        assert!(!user.is_empty(), "whoami returned an empty identity");
        let fixture = tempfile::tempdir().unwrap();
        let content = fixture.path().join("content");
        std::fs::create_dir(&content).unwrap();
        let destination = content.join("inputs.json");
        std::fs::write(&destination, b"previous complete document").unwrap();
        let restore = AclRestoreGuard::new(&user, [content.clone(), destination.clone()]);

        // The old destination grants neither read nor delete. The parent grants
        // writer rights plus DC/delete-child only where replacement needs it:
        // no RD/list, AD/add-subdir, WA/write-attributes, or DE/delete-parent
        // right. A separate inherit-only file ACE gives a newly staged file the
        // rights its owned handle needs.
        set_acl(&destination, &user, "WD,WA,RA,S");
        set_acl(&content, &user, "WD,X,RA,DC,S");
        grant_acl(&content, &user, "IO)(OI)(WD,AD,WA,RA,DE,S", false);
        assert_acl_only_user(&content, &user);
        assert_acl_only_user(&destination, &user);
        let impersonation = TraverseOnlyImpersonation::new().unwrap();

        assert_eq!(
            open_directory_path_with_access(&content, directory_access())
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::PermissionDenied,
            "a broad parent mask must be denied by this ACL"
        );
        assert_eq!(
            std::fs::read(&destination).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied,
            "replacement must not read the old destination"
        );

        let parent = open_directory_path_for_writes_following(&content).unwrap();
        assert_staged_file_acl_denies_read(&parent);
        let (mut staged, created) = open_relative(
            &parent,
            OsStr::new(".inputs.json.test.partial"),
            write_only_delete_file_access(),
            FILE_CREATE,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .unwrap();
        assert_eq!(created, FILE_CREATED);
        ensure_kind(&staged, false).unwrap();
        staged.write_all(b"replacement").unwrap();
        staged.sync_all().unwrap();
        rename_replace(&staged, &parent, OsStr::new("inputs.json")).unwrap();
        drop(staged);
        drop(parent);
        drop(restore);
        drop(impersonation);

        // The no-read publication is complete. Restore the fixture ACLs and use
        // the narrow handle API for byte read-back; staging never required data
        // or extended-attribute reads on its own handle.
        let read_parent = open_directory_path_for_children(&content).unwrap();
        let mut published =
            crate::fsio::artifact_file::open_regular_file_at(&read_parent, "inputs.json").unwrap();
        let mut bytes = Vec::new();
        published.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"replacement");
    }

    /// POSIX replacement keeps publication available when a reader shares
    /// delete on the old destination. The reader retains its old object while
    /// a new open sees the atomically published replacement.
    #[test]
    fn rename_replace_succeeds_while_the_old_destination_is_open() {
        use std::os::windows::fs::OpenOptionsExt;

        let fixture = tempfile::tempdir().unwrap();
        let content = fixture.path().join("content");
        std::fs::create_dir(&content).unwrap();
        let destination = content.join("inputs.json");
        std::fs::write(&destination, b"previous complete document").unwrap();
        let parent = open_directory_path_for_writes_following(&content).unwrap();
        let mut reader = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            .open(&destination)
            .unwrap();

        // Classic replacement has no POSIX semantics and must fail while the
        // reader holds the old destination. std::fs::rename is not this control:
        // its own access-denied fallback already attempts POSIX replacement.
        let (mut classic_staged, created) = open_relative(
            &parent,
            OsStr::new(".inputs.json.classic.partial"),
            write_only_delete_file_access(),
            FILE_CREATE,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .unwrap();
        assert_eq!(created, FILE_CREATED);
        classic_staged.write_all(b"classic replacement").unwrap();
        classic_staged.sync_all().unwrap();
        let error = rename_with_flags(
            &classic_staged,
            &parent,
            OsStr::new("inputs.json"),
            FILE_RENAME_REPLACE_IF_EXISTS,
        )
        .expect_err("class 10 replacement must refuse the open destination");
        assert_eq!(error.raw_os_error(), Some(5), "{error:?}");
        delete(&classic_staged).unwrap();
        drop(classic_staged);

        let (mut staged, created) = open_relative(
            &parent,
            OsStr::new(".inputs.json.test.partial"),
            write_only_delete_file_access(),
            FILE_CREATE,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .unwrap();
        assert_eq!(created, FILE_CREATED);
        ensure_kind(&staged, false).unwrap();
        staged.write_all(b"replacement").unwrap();
        staged.sync_all().unwrap();
        rename_replace(&staged, &parent, OsStr::new("inputs.json")).unwrap();
        drop(staged);

        let mut published =
            crate::fsio::artifact_file::open_regular_file_at(&parent, "inputs.json").unwrap();
        let mut replacement = Vec::new();
        published.read_to_end(&mut replacement).unwrap();
        assert_eq!(replacement, b"replacement");

        reader.seek(SeekFrom::Start(0)).unwrap();
        let mut previous = Vec::new();
        reader.read_to_end(&mut previous).unwrap();
        assert_eq!(previous, b"previous complete document");
        drop(published);
        drop(reader);

        // With every reader closed, classic replacement succeeds through the
        // same class-10 operation used by the unsupported-class fallback.
        let (mut classic_staged, created) = open_relative(
            &parent,
            OsStr::new(".inputs.json.classic-success.partial"),
            write_only_delete_file_access(),
            FILE_CREATE,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .unwrap();
        assert_eq!(created, FILE_CREATED);
        classic_staged.write_all(b"classic final").unwrap();
        classic_staged.sync_all().unwrap();
        rename_with_flags(
            &classic_staged,
            &parent,
            OsStr::new("inputs.json"),
            FILE_RENAME_REPLACE_IF_EXISTS,
        )
        .unwrap();
        drop(classic_staged);
        assert_eq!(std::fs::read(destination).unwrap(), b"classic final");
    }

    #[test]
    fn rename_fallback_executes_classic_retry_only_for_unsupported_status() {
        let flags = FILE_RENAME_REPLACE_IF_EXISTS | FILE_RENAME_POSIX_SEMANTICS;
        for (forced, retries) in [
            (STATUS_NOT_IMPLEMENTED, true),
            (STATUS_INVALID_INFO_CLASS, true),
            (STATUS_INVALID_PARAMETER, true),
            (STATUS_INVALID_DEVICE_REQUEST, true),
            (STATUS_NOT_SUPPORTED, true),
            (0xC000_0022_u32 as i32, false), // STATUS_ACCESS_DENIED
            (0xC000_0043_u32 as i32, false), // STATUS_SHARING_VIOLATION
        ] {
            let fixture = tempfile::tempdir().unwrap();
            let destination = fixture.path().join("inputs.json");
            let staging = fixture.path().join("staged.partial");
            std::fs::write(&destination, b"previous").unwrap();
            let parent = open_directory_path_for_writes_following(fixture.path()).unwrap();
            let (mut staged, _) = open_relative(
                &parent,
                OsStr::new("staged.partial"),
                write_only_delete_file_access(),
                FILE_CREATE,
                FILE_NON_DIRECTORY_FILE,
                FILE_ATTRIBUTE_NORMAL,
            )
            .unwrap();
            staged.write_all(b"replacement").unwrap();
            staged.sync_all().unwrap();
            let mut calls = Vec::new();
            let result = rename_with_flags_using(
                &parent,
                OsStr::new("inputs.json"),
                flags,
                |status_block, information, length, class| {
                    // SAFETY: the shared rename helper supplies the initialized,
                    // aligned buffer, and this callback consumes it synchronously.
                    let actual_flags =
                        unsafe { (*information.cast::<FileRenameInformationEx>()).flags };
                    calls.push((class, actual_flags));
                    if class == FILE_RENAME_INFORMATION_EX_CLASS {
                        return forced;
                    }
                    // SAFETY: the staged handle and the helper's buffer/status
                    // block stay live through this real classic-rename syscall.
                    unsafe {
                        NtSetInformationFile(
                            staged.as_raw_handle(),
                            status_block,
                            information,
                            length,
                            class,
                        )
                    }
                },
            );
            if retries {
                result.expect("unsupported Ex class must retry the real classic rename");
                assert_eq!(
                    calls,
                    [
                        (FILE_RENAME_INFORMATION_EX_CLASS, flags),
                        (FILE_RENAME_INFORMATION_CLASS, FILE_RENAME_REPLACE_IF_EXISTS),
                    ]
                );
                assert_eq!(std::fs::read(&destination).unwrap(), b"replacement");
                assert!(!staging.exists());
            } else {
                assert_eq!(result.unwrap_err().kind(), error_from_status(forced).kind());
                assert_eq!(calls, [(FILE_RENAME_INFORMATION_EX_CLASS, flags)]);
                assert_eq!(std::fs::read(&destination).unwrap(), b"previous");
                assert_eq!(std::fs::read(&staging).unwrap(), b"replacement");
            }
        }
    }

    #[test]
    fn rename_class_selection_preserves_classic_compatibility() {
        let replacing = FILE_RENAME_REPLACE_IF_EXISTS;
        let posix_replacing = replacing | FILE_RENAME_POSIX_SEMANTICS;
        assert_eq!(rename_information_class(0), FILE_RENAME_INFORMATION_CLASS);
        assert_eq!(
            rename_information_class(replacing),
            FILE_RENAME_INFORMATION_CLASS
        );
        assert_eq!(
            rename_information_class(posix_replacing),
            FILE_RENAME_INFORMATION_EX_CLASS
        );

        for status in [
            STATUS_NOT_IMPLEMENTED,
            STATUS_INVALID_INFO_CLASS,
            STATUS_INVALID_PARAMETER,
            STATUS_INVALID_DEVICE_REQUEST,
            STATUS_NOT_SUPPORTED,
        ] {
            assert!(should_fallback_to_classic_replace(posix_replacing, status));
            assert!(!should_fallback_to_classic_replace(replacing, status));
            assert!(!should_fallback_to_classic_replace(0, status));
        }
        assert!(!should_fallback_to_classic_replace(posix_replacing, 0));
        assert!(!should_fallback_to_classic_replace(
            posix_replacing,
            0xC000_0043_u32 as i32 // STATUS_SHARING_VIOLATION
        ));
        assert!(!should_fallback_to_classic_replace(
            posix_replacing,
            0xC000_0022_u32 as i32 // STATUS_ACCESS_DENIED
        ));
    }

    #[test]
    fn component_validation_rejects_paths_and_preserves_direct_child_names() {
        for name in [
            "",
            ".",
            "..",
            "a\\b",
            "a/b",
            "..\\outside",
            "../outside",
            "\\absolute",
            "/absolute",
            "stream:name",
            "nul\0leaf",
        ] {
            let error = wide_component(OsStr::new(name)).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{name:?}");
        }

        for name in ["leaf", ".hidden", "..hidden", "nested..leaf"] {
            let name = OsStr::new(name);
            let expected = name.encode_wide().collect::<Vec<_>>();
            assert_eq!(wide_component(name).unwrap(), expected);
        }
    }
}
