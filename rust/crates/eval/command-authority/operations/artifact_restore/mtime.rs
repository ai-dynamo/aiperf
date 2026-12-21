// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Canonical controller timestamp framing and held-inode metadata operations.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Modified {
    pub seconds: u64,
    pub nanoseconds: u32,
}
impl Modified {
    pub(super) fn header(seconds: u64) -> Self {
        if seconds > 9_223_372_036 {
            Self {
                seconds: 0,
                nanoseconds: 0,
            }
        } else {
            Self {
                seconds,
                nanoseconds: 0,
            }
        }
    }
    pub(super) fn system_time(self) -> io::Result<std::time::SystemTime> {
        std::time::UNIX_EPOCH
            .checked_add(std::time::Duration::new(self.seconds, self.nanoseconds))
            .ok_or_else(invalid)
    }
}

fn byte(input: &mut impl Read) -> io::Result<u8> {
    let mut byte = [0];
    input.read_exact(&mut byte)?;
    Ok(byte[0])
}

pub(super) fn read(input: &mut impl Read, length: u64) -> io::Result<Modified> {
    // This is ONLY the controller's fixed canonical one-field PAX record, not
    // an authored task extension. Parse it without an extension-sized buffer.
    let mut input = input.take(length);
    let mut declared = 0u64;
    let mut digits = false;
    loop {
        let next = byte(&mut input)?;
        if next == b' ' && digits {
            break;
        }
        if !next.is_ascii_digit() {
            return Err(invalid());
        }
        digits = true;
        declared = declared
            .checked_mul(10)
            .and_then(|value| value.checked_add(u64::from(next - b'0')))
            .ok_or_else(invalid)?;
    }
    if declared != length {
        return Err(invalid());
    }
    let mut key = [0; 6];
    input.read_exact(&mut key)?;
    if &key != b"mtime=" {
        return Err(invalid());
    }
    let mut seconds = 0u64;
    let mut digits = false;
    loop {
        let next = byte(&mut input)?;
        if next == b'.' && digits {
            break;
        }
        if !next.is_ascii_digit() {
            return Err(invalid());
        }
        digits = true;
        seconds = seconds
            .checked_mul(10)
            .and_then(|value| value.checked_add(u64::from(next - b'0')))
            .ok_or_else(invalid)?;
    }
    let mut nanoseconds = 0u32;
    for _ in 0..9 {
        let next = byte(&mut input)?;
        if !next.is_ascii_digit() {
            return Err(invalid());
        }
        nanoseconds = nanoseconds * 10 + u32::from(next - b'0');
    }
    if byte(&mut input)? != b'\n'
        || input.limit() != 0
        || seconds
            .checked_mul(1_000_000_000)
            .and_then(|value| value.checked_add(u64::from(nanoseconds)))
            .is_none_or(|value| value > i64::MAX as u64)
    {
        return Err(invalid());
    }
    Ok(Modified {
        seconds,
        nanoseconds,
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Timespec {
    seconds: i64,
    nanoseconds: i64,
}
unsafe extern "C" {
    fn utimensat(
        directory: c_int,
        name: *const c_char,
        times: *const Timespec,
        flags: c_int,
    ) -> c_int;
}

pub(super) fn pinned_time(anchor: &File, modified: Modified) -> io::Result<()> {
    let path =
        CString::new(format!("/proc/self/fd/{}", anchor.as_raw_fd())).map_err(|_| invalid())?;
    let times = [Timespec {
        seconds: modified.seconds as i64,
        nanoseconds: i64::from(modified.nanoseconds),
    }; 2];
    // SAFETY: Linux proc_fd_link pins this held file's f_path; nd_jump_link
    // installs the inode directly, without walking a symlink's authored target.
    // Flags=0 follows ONLY the procfs magic link. A task leaf rename/replacement
    // cannot redirect the operation into a protected inode or the raw target.
    if unsafe { utimensat(-100, path.as_ptr(), times.as_ptr(), 0) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn pinned_regular_metadata(
    anchor: &File,
    mode: u32,
    modified: Modified,
) -> io::Result<()> {
    if !anchor.metadata()?.is_file() {
        return Err(invalid());
    }
    // The magic link addresses the held regular inode even when its ordinary
    // name moved. The caller checks control authority on this same anchor.
    fs::set_permissions(
        format!("/proc/self/fd/{}", anchor.as_raw_fd()),
        fs::Permissions::from_mode(mode),
    )?;
    pinned_time(anchor, modified)
}
