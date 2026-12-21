// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Owned-inode DATA timestamp application and no-follow COPY hardlink modes.

use super::*;
use crate::runs::trial::artifact::payload::mtime::Timestamp;

impl Tree {
    pub(super) fn timestamp(
        &mut self,
        path: &Path,
        scope: &Path,
        time: Timestamp,
    ) -> io::Result<()> {
        if std::mem::size_of::<libc::time_t>() < 8 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "artifact timestamp requires a 64-bit host time_t",
            ));
        }
        let address = self.resolve(path, true, false, false, scope, 0o777)?;
        let times = [libc::timespec {
            tv_sec: time.seconds as libc::time_t,
            tv_nsec: time.nanoseconds as libc::c_long,
        }; 2];
        if address.path.as_os_str().is_empty() {
            // SAFETY: fixed '.' names this held root, not task link text.
            return syscall(unsafe {
                libc::utimensat(
                    self.root.0.as_raw_fd(),
                    c".".as_ptr(),
                    times.as_ptr(),
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            });
        }
        let stat = address
            .parent()?
            .metadata(&address.leaf)?
            .ok_or_else(|| io::Error::from_raw_os_error(libc::ENOENT))?;
        let node = self.owned(&address.path, &stat)?;
        if node.kind == MemberKind::Dir {
            let directory = address.parent()?.child(&address.leaf)?;
            let metadata = directory.0.metadata()?;
            if metadata.dev() != node.device || metadata.ino() != node.inode {
                return Err(refused());
            }
            // SAFETY: fixed '.' names the verified held directory only.
            syscall(unsafe {
                libc::utimensat(
                    directory.0.as_raw_fd(),
                    c".".as_ptr(),
                    times.as_ptr(),
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            })
        } else if node.kind == MemberKind::File {
            let file = address.parent()?.regular(&address.leaf, false)?;
            let metadata = file.metadata()?;
            if metadata.dev() != node.device || metadata.ino() != node.inode {
                return Err(refused());
            }
            // SAFETY: futimens changes only this verified regular inode.
            syscall(unsafe { libc::futimens(file.as_raw_fd(), times.as_ptr()) })
        } else {
            Err(refused())
        }
    }

    pub(super) fn deferred_directory_timestamp(
        &mut self,
        path: &Path,
        scope: &Path,
        payload: &ArtifactPayload,
        ordinal: usize,
    ) -> io::Result<()> {
        // tarfile re-filters, then lstat-checks directory entries before fixup.
        let address = match self.resolve(path, false, false, false, scope, 0o777) {
            Ok(address) => address,
            Err(error) if is_host_authority_boundary(&error) || error.raw_os_error().is_some() => {
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        if !address.path.as_os_str().is_empty() {
            let Some(stat) = address.parent()?.metadata(&address.leaf)? else {
                return Ok(());
            };
            if self.owned(&address.path, &stat)?.kind != MemberKind::Dir {
                return Ok(());
            }
        }
        let time = payload.data_timestamp(ordinal).map_err(io::Error::other)?;
        tolerate_utime(self.timestamp(&address.path, scope, time))
    }

    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    pub(super) fn copy_time(&self, address: &Address, time: Timestamp) -> io::Result<()> {
        if std::mem::size_of::<libc::time_t>() < 8 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "artifact timestamp requires a 64-bit host time_t",
            ));
        }
        let stat = address
            .parent()?
            .metadata(&address.leaf)?
            .ok_or_else(invalid)?;
        let node = self.owned(&address.path, &stat)?;
        let identity = (node.device, node.inode);
        let leaf = name(&address.leaf)?;
        let times = [libc::timespec {
            tv_sec: time.seconds as libc::time_t,
            tv_nsec: time.nanoseconds as libc::c_long,
        }; 2];
        // SAFETY: private owned parent and one checked leaf. NOFOLLOW preserves
        // the symlink inode even when its raw text escapes the data tree.
        syscall(unsafe {
            libc::utimensat(
                address.parent()?.0.as_raw_fd(),
                leaf.as_ptr(),
                times.as_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        })?;
        let after = address
            .parent()?
            .metadata(&address.leaf)?
            .ok_or_else(invalid)?;
        if identity != (after.st_dev as u64, after.st_ino as u64) {
            return Err(refused());
        }
        Ok(())
    }

    pub(super) fn copy_hardlink_mode(&mut self, address: &Address, mode: u32) -> io::Result<()> {
        let stat = address
            .parent()?
            .metadata(&address.leaf)?
            .ok_or_else(invalid)?;
        if self.owned(&address.path, &stat)?.kind == MemberKind::Symlink {
            return Ok(());
        }
        let leaf = name(&address.leaf)?;
        // SAFETY: held parent plus a single leaf, checked owned above. The flag
        // excludes final-link traversal even if the entry changes concurrently.
        syscall(unsafe {
            libc::fchmodat(
                address.parent()?.0.as_raw_fd(),
                leaf.as_ptr(),
                (mode & 0o7777) as libc::mode_t,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        })
    }
}

pub(super) fn append_timestamp<W: Write>(
    builder: &mut tar::Builder<W>,
    time: Timestamp,
) -> io::Result<()> {
    let field = format!("mtime={}.{:09}\n", time.seconds, time.nanoseconds);
    let mut length = field.len() + 2;
    loop {
        let next = field.len() + length.to_string().len() + 1;
        if next == length {
            break;
        }
        length = next;
    }
    let record = format!("{length} {field}");
    let mut header = tar::Header::new_gnu();
    header.set_path("./PaxHeaders/mtime")?;
    header.set_entry_type(tar::EntryType::new(b'x'));
    header.set_mode(0o600);
    header.set_size(record.len() as u64);
    header.set_cksum();
    builder.append(&header, record.as_bytes())
}

pub(super) fn tolerate_utime(result: io::Result<()>) -> io::Result<()> {
    // tarfile.utime wraps OSError as ExtractError; default errorlevel=1 ignores
    // it. Conversion ValueError/OverflowError and custody/authority errors do not.
    match result {
        Err(error) if error.raw_os_error().is_some() => Ok(()),
        result => result,
    }
}

pub(super) fn directory_order(raw: &[u8]) -> io::Result<Vec<u32>> {
    // Match Python UTF-8+surrogateescape string ordering, including invalid-byte
    // names versus non-BMP names, rather than sorting locale/host Path values.
    let raw = &raw[..raw
        .iter()
        .rposition(|byte| *byte != b'/')
        .map_or(0, |last| last + 1)];
    let mut characters = Vec::new();
    characters
        .try_reserve_exact(raw.len())
        .map_err(io::Error::other)?;
    for chunk in raw.utf8_chunks() {
        characters.extend(chunk.valid().chars().map(u32::from));
        characters.extend(chunk.invalid().iter().map(|byte| 0xdc00 + u32::from(*byte)));
    }
    Ok(characters)
}

#[cfg(test)]
mod tests;
