// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cursor-independent reads of held Windows files, including unshared anonymous
//! tempfiles. ReadProcessMemory copies only this process's bounded owned view,
//! returning mapped-file/in-page faults as I/O failures instead of dereferencing.

use std::fs::File;
use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

use windows_sys::Win32::System::{
    Diagnostics::Debug::ReadProcessMemory,
    Memory::{
        CreateFileMappingW, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READONLY, UnmapViewOfFile,
    },
    SystemInformation::{GetSystemInfo, SYSTEM_INFO},
    Threading::GetCurrentProcess,
};

use crate::fsio::artifact_file::IoCleanupFailure;

pub(super) struct Reader<'a> {
    file: &'a File,
    granularity: u64,
}

struct View(Option<MEMORY_MAPPED_VIEW_ADDRESS>);
impl View {
    fn close(&mut self) -> io::Result<()> {
        if let Some(address) = self.0 {
            // SAFETY: this still-owned view has not been unmapped or exposed.
            if unsafe { UnmapViewOfFile(address) } == 0 {
                return Err(io::Error::last_os_error());
            }
            self.0 = None;
        }
        Ok(())
    }
}
impl Drop for View {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

impl<'a> Reader<'a> {
    pub(super) fn new(file: &'a File) -> io::Result<Self> {
        let mut info = SYSTEM_INFO::default();
        // SAFETY: info is a writable correctly sized SYSTEM_INFO.
        unsafe {
            GetSystemInfo(&mut info);
        }
        if info.dwAllocationGranularity == 0 {
            return Err(io::Error::other("invalid private read mapping granularity"));
        }
        Ok(Self {
            file,
            granularity: u64::from(info.dwAllocationGranularity),
        })
    }

    pub(super) fn read(&self, bytes: &mut [u8], position: u64) -> io::Result<usize> {
        let count = bytes.len().min(8192);
        if count == 0 {
            return Ok(0);
        }
        let base = position / self.granularity * self.granularity;
        let displacement = usize::try_from(position - base).map_err(|_| super::invalid())?;
        let length = displacement.checked_add(count).ok_or_else(super::invalid)?;
        // Create/release the section within this read, before callers can append
        // to the same spill. A live section must not pin a spill's earlier EOF.
        // SAFETY: file is a live held handle; no name or security descriptor is
        // supplied, no write permission is requested, and zero size uses its EOF.
        let mapping = unsafe {
            CreateFileMappingW(
                self.file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: successful CreateFileMappingW returned a newly owned handle.
        let mapping = unsafe { OwnedHandle::from_raw_handle(mapping) };
        // SAFETY: mapping is owned, the offset is allocation-granularity aligned,
        // and the caller already bounds this nonzero view to the held member EOF.
        let address = unsafe {
            MapViewOfFile(
                mapping.as_raw_handle(),
                FILE_MAP_READ,
                (base >> 32) as u32,
                base as u32,
                length,
            )
        };
        if address.Value.is_null() {
            return Err(io::Error::last_os_error());
        }
        let mut view = View(Some(address));
        let source = address.Value.cast::<u8>().wrapping_add(displacement);
        let mut copied = 0;
        // SAFETY: the source is our still-owned bounded mapping, the destination
        // is this writable slice, and the process handle is always our own. The
        // OS checks/faults the view; no Rust slice dereferences mapped file bytes.
        let success = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                source.cast(),
                bytes.as_mut_ptr().cast(),
                count,
                &mut copied,
            )
        };
        let result = if success == 0 {
            Err(io::Error::last_os_error())
        } else if copied != count {
            Err(io::ErrorKind::UnexpectedEof.into())
        } else {
            Ok(copied)
        };
        if let Err(cleanup) = view.close() {
            let primary = result
                .err()
                .unwrap_or_else(|| io::Error::other("private mapped read completed"));
            return Err(io::Error::new(
                primary.kind(),
                IoCleanupFailure { primary, cleanup },
            ));
        }
        result
    }
}
