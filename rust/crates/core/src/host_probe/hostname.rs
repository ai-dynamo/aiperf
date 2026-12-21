// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! This host's own name.
//!
//! Exported artifacts stamp the collection host so a reader can tell which
//! machine produced a file. That is an operating-system fact, not a Python one,
//! so the native binary can report the same thing the reference
//! implementation's `socket.gethostname()` does — on the platforms that expose
//! it. Where a platform has no read here the fact is *absent*, never a
//! placeholder: a made-up host name in an artifact is a fabricated provenance
//! claim, which is worse than a missing one.

/// Longest host name this reads, excluding the terminator. POSIX `HOST_NAME_MAX`
/// is 255 on both Linux and macOS, and the buffer carries one extra byte so a
/// maximal name still arrives NUL-terminated.
#[cfg(unix)]
const MAX_HOST_NAME_BYTES: usize = 255;

/// This host's name as the operating system reports it.
///
/// `None` when the read fails, or when the value is empty or not UTF-8. Callers
/// omit the fact rather than substituting a placeholder.
#[cfg(unix)]
#[must_use]
pub fn hostname() -> Option<String> {
    let mut buffer = [0u8; MAX_HOST_NAME_BYTES + 1];
    // SAFETY: `buffer` is valid for writes of `buffer.len()` bytes for the
    // duration of the call, and `gethostname` writes at most that many.
    let status = unsafe { libc::gethostname(buffer.as_mut_ptr().cast(), buffer.len()) };
    if status != 0 {
        return None;
    }
    // POSIX leaves a truncated name unterminated; a buffer with no NUL is
    // treated as unreadable rather than guessed at.
    let length = buffer.iter().position(|byte| *byte == 0)?;
    let name = std::str::from_utf8(&buffer[..length]).ok()?;
    (!name.is_empty()).then(|| name.to_owned())
}

/// This host's name, unavailable on platforms with no portable read here.
///
/// Windows has no `gethostname`; the only portable spellings are environment
/// variables that a caller may have overridden, which would make the stamped
/// value describe something other than the host. Absent is the honest answer.
#[cfg(not(unix))]
#[must_use]
pub fn hostname() -> Option<String> {
    None
}

#[cfg(all(test, unix))]
mod tests {
    use super::hostname;

    #[test]
    fn hostname_is_a_nonempty_utf8_name_when_available() {
        // A container without a host name is possible; the contract is only
        // that a present value is a real, non-empty name.
        if let Some(name) = hostname() {
            assert!(!name.is_empty(), "a present host name is never empty");
            assert!(
                !name.contains('\0'),
                "a host name never carries a NUL terminator"
            );
        }
    }
}
