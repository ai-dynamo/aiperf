// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Windows handle-relative, reparse-point-safe recorded-agent acquisition.

use std::ffi::{OsStr, OsString, c_void};
use std::fs::File;
use std::mem::{offset_of, size_of};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};
use std::path::{Component, Path, PathBuf, Prefix};
use std::ptr;

const SYNCHRONIZE_ACCESS: u32 = 0x0010_0000;
const FILE_READ_DATA: u32 = 0x0001;
const FILE_LIST_DIRECTORY: u32 = 0x0001;
const FILE_TRAVERSE: u32 = 0x0020;
const FILE_READ_ATTRIBUTES: u32 = 0x0080;

const FILE_SHARE_READ: u32 = 0x0000_0001;
const FILE_SHARE_WRITE: u32 = 0x0000_0002;
const FILE_SHARE_DELETE: u32 = 0x0000_0004;
const FILE_SHARE_ALL: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;

const OPEN_EXISTING: u32 = 3;
const FILE_OPEN: u32 = 1;
const FILE_DIRECTORY_FILE: u32 = 0x0000_0001;
const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x0000_0020;
const FILE_NON_DIRECTORY_FILE: u32 = 0x0000_0040;
const FILE_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
const OBJ_CASE_INSENSITIVE: u32 = 0x0000_0040;

const FILE_ATTRIBUTE_TAG_INFO_CLASS: i32 = 9;
const FILE_NAMES_INFORMATION_CLASS: u32 = 12;
const STATUS_NO_MORE_FILES: i32 = 0x8000_0006_u32 as i32;
const INVALID_HANDLE_VALUE: RawHandle = -1_isize as RawHandle;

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

#[repr(C)]
struct FileAttributeTagInfo {
    file_attributes: u32,
    reparse_tag: u32,
}

#[repr(C)]
struct FileNamesInformation {
    next_entry_offset: u32,
    file_index: u32,
    file_name_length: u32,
    file_name: [u16; 1],
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileW(
        file_name: *const u16,
        desired_access: u32,
        share_mode: u32,
        security_attributes: *mut c_void,
        creation_disposition: u32,
        flags_and_attributes: u32,
        template_file: RawHandle,
    ) -> RawHandle;

    fn GetFileInformationByHandleEx(
        file: RawHandle,
        class: i32,
        information: *mut c_void,
        information_size: u32,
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

fn nt_error(status: i32) -> std::io::Error {
    // SAFETY: conversion has no preconditions and retains no arguments.
    let code = unsafe { RtlNtStatusToDosError(status) };
    std::io::Error::from_raw_os_error(code as i32)
}

fn wide_component(name: &OsStr) -> std::io::Result<Vec<u16>> {
    let wide = name.encode_wide().collect::<Vec<_>>();
    if wide.is_empty()
        || wide.contains(&0)
        || wide.contains(&(b':' as u16))
        || wide.len().saturating_mul(size_of::<u16>()) > u16::MAX as usize
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "source path has an invalid Windows component",
        ));
    }
    Ok(wide)
}

fn nt_open_relative(
    parent: &File,
    name: &OsStr,
    is_directory: Option<bool>,
) -> std::io::Result<File> {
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
    let options = match is_directory {
        Some(true) => FILE_DIRECTORY_FILE,
        Some(false) => FILE_NON_DIRECTORY_FILE,
        None => 0,
    };
    let access = desired_access(is_directory);
    // SAFETY: every pointer describes a live, correctly sized object for the
    // duration of the call; a successful handle is transferred exactly once.
    let status = unsafe {
        NtCreateFile(
            &mut handle,
            access,
            &mut object_attributes,
            &mut status_block,
            ptr::null_mut(),
            FILE_ATTRIBUTE_NORMAL,
            FILE_SHARE_ALL,
            FILE_OPEN,
            options | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT,
            ptr::null_mut(),
            0,
        )
    };
    if status < 0 {
        return Err(nt_error(status));
    }
    // SAFETY: successful NtCreateFile returned one owned handle.
    let file = unsafe { File::from_raw_handle(handle) };
    ensure_kind(&file, is_directory)?;
    Ok(file)
}

fn desired_access(is_directory: Option<bool>) -> u32 {
    let type_access = if is_directory == Some(true) {
        FILE_LIST_DIRECTORY | FILE_TRAVERSE
    } else {
        FILE_READ_DATA
    };
    type_access | FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS
}

fn attributes(file: &File) -> std::io::Result<FileAttributeTagInfo> {
    let mut information = FileAttributeTagInfo {
        file_attributes: 0,
        reparse_tag: 0,
    };
    // SAFETY: `information` is live and its exact size is supplied.
    let result = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_ATTRIBUTE_TAG_INFO_CLASS,
            ptr::from_mut(&mut information).cast(),
            size_of::<FileAttributeTagInfo>() as u32,
        )
    };
    if result == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(information)
    }
}

fn ensure_kind(file: &File, is_directory: Option<bool>) -> std::io::Result<()> {
    let information = attributes(file)?;
    let actual_directory = information.file_attributes & FILE_ATTRIBUTE_DIRECTORY != 0;
    if information.file_attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0
        || is_directory.is_some_and(|expected| actual_directory != expected)
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "source is a reparse point or has the wrong filesystem type",
        ));
    }
    Ok(())
}

pub(super) fn open_directory_absolute(path: &Path) -> std::io::Result<File> {
    let mut components = path.components();
    let mut anchor = PathBuf::new();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Windows acquisition root must be absolute",
        ));
    };
    anchor.push(prefix.as_os_str());
    if !matches!(components.next(), Some(Component::RootDir)) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Windows acquisition root must be drive-absolute",
        ));
    }
    anchor.push(Path::new("\\"));

    let mut directory = open_directory_path(anchor.as_os_str())?;
    for component in components {
        let name = match component {
            Component::Normal(name) => name,
            Component::ParentDir => OsStr::new(".."),
            Component::CurDir => continue,
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Windows acquisition root has an invalid component",
                ));
            }
        };
        directory = nt_open_relative(&directory, name, Some(true))?;
    }
    Ok(directory)
}

pub(super) fn open_current_directory() -> std::io::Result<File> {
    open_directory_path(OsStr::new("."))
}

fn open_directory_path(path: &OsStr) -> std::io::Result<File> {
    let mut wide = path.encode_wide().collect::<Vec<_>>();
    if wide.contains(&0) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Windows acquisition root contains NUL",
        ));
    }
    wide.push(0);
    // SAFETY: `wide` is NUL-terminated and all optional pointers are null.
    let handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            FILE_LIST_DIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS,
            FILE_SHARE_ALL,
            ptr::null_mut(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: CreateFileW returned one owned handle.
    let directory = unsafe { File::from_raw_handle(handle) };
    ensure_kind(&directory, Some(true))?;
    Ok(directory)
}

pub(super) fn normalize_absolute_namespace(path: &Path) -> std::io::Result<PathBuf> {
    normalize_absolute_namespace_with_parents(path, false)
}

pub(super) fn normalize_root_namespace(path: &Path) -> std::io::Result<PathBuf> {
    normalize_absolute_namespace_with_parents(path, true)
}

fn normalize_absolute_namespace_with_parents(
    path: &Path,
    allow_parents: bool,
) -> std::io::Result<PathBuf> {
    let mut components = path.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Windows path must be absolute",
        ));
    };
    let mut normalized = match prefix.kind() {
        Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => {
            PathBuf::from(format!(r"\\?\{}:\", char::from(drive)))
        }
        Prefix::UNC(server, share) | Prefix::VerbatimUNC(server, share) => {
            let mut wide = OsStr::new(r"\\?\UNC\").encode_wide().collect::<Vec<_>>();
            wide.extend(server.encode_wide());
            wide.push(b'\\' as u16);
            wide.extend(share.encode_wide());
            wide.push(b'\\' as u16);
            PathBuf::from(OsString::from_wide(&wide))
        }
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "unsupported Windows path prefix",
            ));
        }
    };
    if !matches!(components.next(), Some(Component::RootDir)) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Windows path must be drive-absolute or UNC-absolute",
        ));
    }
    for component in components {
        match component {
            Component::Normal(name) => normalized.push(name),
            Component::CurDir => {}
            Component::ParentDir if allow_parents => {
                normalized.pop();
            }
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Windows path has an invalid component",
                ));
            }
        }
    }
    Ok(normalized)
}

pub(super) fn open_root_beneath(root: &File, relative: &Path) -> std::io::Result<File> {
    let mut directory = root.try_clone()?;
    for component in relative.components() {
        let name = match component {
            Component::Normal(name) => name,
            Component::ParentDir => OsStr::new(".."),
            Component::CurDir => continue,
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Windows acquisition root has an invalid component",
                ));
            }
        };
        directory = nt_open_relative(&directory, name, Some(true))?;
    }
    Ok(directory)
}

pub(super) fn absolute_anchor(path: &Path) -> std::io::Result<PathBuf> {
    let normalized = normalize_absolute_namespace(path)?;
    let mut components = normalized.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Windows path must be absolute",
        ));
    };
    if !matches!(components.next(), Some(Component::RootDir)) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Windows path must be absolute",
        ));
    }
    let mut anchor = PathBuf::from(prefix.as_os_str());
    anchor.push(Path::new("\\"));
    Ok(anchor)
}

pub(super) fn open_beneath(
    root: &File,
    relative: &Path,
    final_kind: Option<bool>,
) -> std::io::Result<File> {
    let mut directory = root.try_clone()?;
    let mut components = relative.components().peekable();
    while let Some(component) = components.next() {
        let Component::Normal(name) = component else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "source path has an invalid component",
            ));
        };
        if components.peek().is_none() {
            return nt_open_relative(&directory, name, final_kind);
        }
        directory = nt_open_relative(&directory, name, Some(true))?;
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "source path has no file name",
    ))
}

pub(super) fn read_directory_names(
    directory: &File,
    maximum_entries: usize,
) -> std::io::Result<Vec<OsString>> {
    let mut storage = vec![0_usize; 8192];
    let mut names = Vec::new();
    let mut restart_scan = 1;
    loop {
        let mut status_block = IoStatusBlock {
            status_or_pointer: 0,
            information: 0,
        };
        // SAFETY: `storage` is aligned, writable, and its byte length is supplied;
        // the directory handle was opened for synchronous enumeration.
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
            return Err(nt_error(status));
        }

        let used = status_block.information;
        if used > storage.len() * size_of::<usize>() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Windows directory enumeration exceeded its output buffer",
            ));
        }
        let mut offset = 0_usize;
        while offset < used {
            let header_size = offset_of!(FileNamesInformation, file_name);
            if used - offset < header_size {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Windows directory enumeration returned a truncated entry",
                ));
            }
            // SAFETY: bounds above cover the fixed header and the buffer is aligned.
            let entry = unsafe {
                &*storage
                    .as_ptr()
                    .cast::<u8>()
                    .add(offset)
                    .cast::<FileNamesInformation>()
            };
            let name_bytes = entry.file_name_length as usize;
            if !name_bytes.is_multiple_of(size_of::<u16>())
                || name_bytes > used - offset - header_size
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Windows directory enumeration returned an invalid name",
                ));
            }
            // SAFETY: the validated flexible tail is UTF-16 aligned and in bounds.
            let wide = unsafe {
                std::slice::from_raw_parts(
                    ptr::addr_of!(entry.file_name).cast::<u16>(),
                    name_bytes / size_of::<u16>(),
                )
            };
            let name = OsString::from_wide(wide);
            if name != OsStr::new(".") && name != OsStr::new("..") {
                if names.len() == maximum_entries {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "recorded-agent directory exceeds entry limit",
                    ));
                }
                names.push(name);
            }
            if entry.next_entry_offset == 0 {
                break;
            }
            let next = entry.next_entry_offset as usize;
            if next < header_size || next > used - offset {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Windows directory enumeration returned an invalid offset",
                ));
            }
            offset += next;
        }
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{
        FILE_READ_DATA, FILE_TRAVERSE, desired_access, normalize_absolute_namespace,
        normalize_root_namespace,
    };

    #[test]
    fn relative_open_access_is_type_sensitive() {
        assert_eq!(desired_access(Some(false)) & FILE_READ_DATA, FILE_READ_DATA);
        assert_eq!(desired_access(Some(false)) & FILE_TRAVERSE, 0);
        assert_eq!(desired_access(None) & FILE_READ_DATA, FILE_READ_DATA);
        assert_eq!(desired_access(None) & FILE_TRAVERSE, 0);
        assert_eq!(desired_access(Some(true)) & FILE_TRAVERSE, FILE_TRAVERSE);
    }

    #[test]
    fn ordinary_and_extended_drive_paths_normalize_to_one_namespace() {
        assert_eq!(
            normalize_absolute_namespace(Path::new(r"C:\replay\recording.json")).unwrap(),
            normalize_absolute_namespace(Path::new(r"\\?\C:\replay\recording.json")).unwrap()
        );
    }

    #[test]
    fn authored_root_normalization_preserves_parent_component_semantics() {
        assert_eq!(
            normalize_root_namespace(Path::new(r"C:\replay\detour\..")).unwrap(),
            normalize_root_namespace(Path::new(r"C:\replay")).unwrap()
        );
    }
}
