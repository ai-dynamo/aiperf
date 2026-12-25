// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inherited, size-sealed pause ledger; no pathname, PVC write, or task credential.

use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::process::CommandExt;
use std::process::Command;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};

use aiperf_core::clock::budget::BudgetPauseSource;

use crate::kube::deployment::authority::{EngineState, PauseInterval};
use crate::kube::deployment::process::NativeEngine;

#[repr(C)]
struct Ledger {
    publishing: AtomicBool,
    sequence: AtomicU64,
    excluded_ns: AtomicI64,
}

/// Coherent child-observed allowance frontier, not merely a persisted proposal.
/// Capture this at the result seal cut; later cleanup pauses cannot replace it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PauseFrontier {
    /// Last contiguous interval actually published to this engine incarnation.
    pub sequence: u64,
    /// Cumulative conservative allowance exclusion through that interval.
    pub excluded_ns: i64,
}

const SIZE: usize = std::mem::size_of::<Ledger>();
const SEALS: libc::c_int = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

struct Mapping(NonNull<Ledger>);

// SAFETY: the size-sealed mapping remains live until Drop. Its only accessed
// objects are aligned atomics; all cross-thread/process access is atomic.
unsafe impl Send for Mapping {}
// SAFETY: the same atomic-only access rule allows concurrent shared readers.
unsafe impl Sync for Mapping {}

impl Mapping {
    fn new(file: &File, writable: bool) -> io::Result<Self> {
        if file.metadata()?.len() != SIZE as u64 {
            return Err(io::Error::from(io::ErrorKind::InvalidData));
        }
        // SAFETY: F_GET_SEALS has no pointer arguments and does not mutate the fd.
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 || seals & SEALS != SEALS {
            return Err(io::Error::from(io::ErrorKind::InvalidData));
        }
        let protection = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        // SAFETY: mapping is file-backed, offset zero, with its size checked
        // above and protected against truncation. mmap supplies atomic alignment.
        let pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                SIZE,
                protection,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if pointer == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let pointer = NonNull::new(pointer.cast::<Ledger>())
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidData))?;
        Ok(Self(pointer))
    }

    fn ledger(&self) -> &Ledger {
        // SAFETY: Mapping owns the live, aligned atomic mapping for this borrow.
        unsafe { self.0.as_ref() }
    }

    fn frontier(&self) -> io::Result<PauseFrontier> {
        let ledger = self.ledger();
        // Sequential consistency across all three atomics prevents a mixed cut.
        // Sequence never wraps, so a complete intervening publication is detected
        // even when both publishing observations are false. Never spin on a dead
        // or suspended writer: the caller can retry or refuse sealing.
        let sequence = ledger.sequence.load(Ordering::SeqCst);
        if ledger.publishing.load(Ordering::SeqCst) {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        let excluded_ns = ledger.excluded_ns.load(Ordering::SeqCst);
        if ledger.publishing.load(Ordering::SeqCst)
            || ledger.sequence.load(Ordering::SeqCst) != sequence
        {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        if excluded_ns < 0 || sequence == 0 && excluded_ns != 0 {
            return Err(io::Error::from(io::ErrorKind::InvalidData));
        }
        Ok(PauseFrontier {
            sequence,
            excluded_ns,
        })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: exactly this allocation was returned by mmap and is owned here.
        unsafe { libc::munmap(self.0.as_ptr().cast(), SIZE) };
    }
}

/// Supervisor-only writer. Publish an observed pause before SIGCONT, never after.
pub struct PauseWriter {
    file: Arc<File>,
    mapping: Mapping,
}

impl PauseWriter {
    /// Creates a fresh zero-offset engine-incarnation ledger, sealed against resize.
    pub fn new() -> io::Result<Self> {
        // SAFETY: name is a fixed NUL-terminated literal; flags request owned fd.
        let fd = unsafe {
            libc::memfd_create(
                c"aiperf-eval-pause".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: memfd_create returned a new owned descriptor.
        let file = unsafe { File::from_raw_fd(fd) };
        file.set_len(SIZE as u64)?;
        // SAFETY: F_ADD_SEALS receives an integer mask, not a pointer.
        if unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, SEALS) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let mapping = Mapping::new(&file, true)?;
        Ok(Self {
            file: Arc::new(file),
            mapping,
        })
    }

    /// Keeps this exact descriptor across the trusted engine exec only.
    /// The engine restores CLOEXEC before creating any subprocesses.
    pub fn inherit_for(&self, command: &mut Command) -> RawFd {
        let file = self.file.clone();
        let fd = file.as_raw_fd();
        // SAFETY: pre_exec captures an owned file and calls only fcntl. The
        // change is confined to the post-fork child descriptor table.
        unsafe {
            command.pre_exec(move || {
                if libc::fcntl(file.as_raw_fd(), libc::F_SETFD, 0) < 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        fd
    }

    /// Adds only the guard's conservatively observed stopped interval.
    pub fn publish_stopped(
        &mut self,
        engine: &NativeEngine,
        interval: PauseInterval,
    ) -> io::Result<()> {
        if engine.state() != EngineState::Stopped {
            return Err(io::Error::from(io::ErrorKind::InvalidInput));
        }
        self.advance(interval.sequence, interval.excluded_ns)
    }

    fn advance(&mut self, sequence: u64, excluded_ns: i64) -> io::Result<()> {
        let prior = self.mapping.frontier()?;
        if excluded_ns < 0 || prior.sequence.checked_add(1) != Some(sequence) {
            return Err(io::Error::from(io::ErrorKind::InvalidInput));
        }
        let next = prior
            .excluded_ns
            .checked_add(excluded_ns)
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidData))?;
        let ledger = self.mapping.ledger();
        // Single supervisor writer; no fallible work occurs inside publication.
        ledger.publishing.store(true, Ordering::SeqCst);
        ledger.excluded_ns.store(next, Ordering::SeqCst);
        ledger.sequence.store(sequence, Ordering::SeqCst);
        ledger.publishing.store(false, Ordering::SeqCst);
        Ok(())
    }

    /// Creates a read-only worker-shareable view of this incarnation.
    pub fn reader(&self) -> io::Result<PauseReader> {
        PauseReader::from_file(self.file.try_clone()?)
    }
}

/// Read-only view shared by every engine worker, never by a task Pod.
pub struct PauseReader {
    mapping: Mapping,
}

impl PauseReader {
    /// Validates a caller-owned inherited descriptor and immediately restores CLOEXEC.
    /// The caller transfers fd ownership before starting worker or subprocess threads.
    pub fn from_file(file: File) -> io::Result<Self> {
        // SAFETY: F_SETFD changes flags on this caller-owned descriptor only.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let mapping = Mapping::new(&file, false)?;
        mapping.frontier()?;
        Ok(Self { mapping })
    }

    /// Take one coherent sequence/offset cut. A concurrent or interrupted
    /// publication returns WouldBlock, never a mixed or fabricated frontier.
    pub fn frontier(&self) -> io::Result<PauseFrontier> {
        self.mapping.frontier()
    }
}

impl BudgetPauseSource for PauseReader {
    fn excluded_ns(&self) -> i64 {
        self.mapping.ledger().excluded_ns.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_view_observes_cumulative_atomic_publication() {
        let mut writer = PauseWriter::new().unwrap();
        let reader = Arc::new(writer.reader().unwrap());
        assert_eq!(reader.excluded_ns(), 0);
        writer.advance(1, 27).unwrap();
        let worker = reader.clone();
        assert_eq!(
            std::thread::spawn(move || worker.excluded_ns())
                .join()
                .unwrap(),
            27
        );
        writer.advance(2, 3).unwrap();
        assert_eq!(reader.excluded_ns(), 30);
        assert_eq!(
            reader.frontier().unwrap(),
            PauseFrontier {
                sequence: 2,
                excluded_ns: 30
            }
        );
    }

    #[test]
    fn publication_requires_contiguous_full_width_sequences_and_checked_offsets() {
        let mut writer = PauseWriter::new().unwrap();
        assert!(writer.advance(0, 0).is_err());
        assert!(writer.advance(2, 1).is_err());
        assert!(writer.advance(1, -1).is_err());
        writer.advance(1, i64::MAX).unwrap();
        let cut = writer.reader().unwrap().frontier().unwrap();
        assert!(writer.advance(1, 0).is_err());
        assert!(writer.advance(2, 1).is_err());
        assert_eq!(writer.reader().unwrap().frontier().unwrap(), cut);
        writer
            .mapping
            .ledger()
            .sequence
            .store(u64::MAX - 1, Ordering::SeqCst);
        writer.advance(u64::MAX, 0).unwrap();
        assert!(writer.advance(0, 0).is_err());
        assert_eq!(
            writer.reader().unwrap().frontier().unwrap().sequence,
            u64::MAX
        );
    }

    #[test]
    fn interrupted_publication_is_unavailable_without_spinning() {
        let writer = PauseWriter::new().unwrap();
        let reader = writer.reader().unwrap();
        writer
            .mapping
            .ledger()
            .publishing
            .store(true, Ordering::SeqCst);
        assert_eq!(
            reader.frontier().unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
    }

    #[test]
    fn concurrent_cuts_never_mix_sequence_and_offset() {
        let mut writer = PauseWriter::new().unwrap();
        let reader = writer.reader().unwrap();
        let thread = std::thread::spawn(move || {
            for sequence in 1..=100_000 {
                writer.advance(sequence, 3).unwrap();
            }
        });
        while !thread.is_finished() {
            match reader.frontier() {
                Ok(cut) => assert_eq!(cut.excluded_ns, cut.sequence as i64 * 3),
                Err(error) => assert_eq!(error.kind(), io::ErrorKind::WouldBlock),
            }
        }
        thread.join().unwrap();
        assert_eq!(
            reader.frontier().unwrap(),
            PauseFrontier {
                sequence: 100_000,
                excluded_ns: 300_000
            }
        );
    }

    #[test]
    fn shape_seals_prevent_late_truncation_and_growth() {
        let writer = PauseWriter::new().unwrap();
        assert!(writer.file.set_len(0).is_err());
        assert!(writer.file.set_len((SIZE + 1) as u64).is_err());
        assert_eq!(writer.reader().unwrap().excluded_ns(), 0);
    }
}
