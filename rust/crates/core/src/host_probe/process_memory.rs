// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded Linux process-memory snapshots with proportional shared-page accounting.
//!
//! PSS is a point-in-time sample, not a kernel high-water mark. `VmHWM` is the
//! kernel's peak RSS. Status and smaps are separate reads rather than an atomic
//! snapshot, and sampling itself has a small allocation cost.
//!
//! Scoped samples aggregate every process in one scope. `OwnedTree` — the
//! production owned scope — follows the `/proc` PPID chain from an
//! identity-pinned root: descendants are owned whether or not they created a
//! new session, unrelated same-session processes are never counted, and a root
//! whose identity is absent or mismatched fails the read rather than degrading
//! to a session or empty-tree aggregate. The read accepts any explicit root, so
//! it is a generic measurement API; a foreign anchor (the native parent's
//! identity, carried to the engine child) must instead be admitted through
//! [`ProcessMemoryScope::owned_tree_rooted_at`], which additionally requires the
//! root to be reached as this process or an ancestor of it — without that check
//! the tree could be an unrelated subtree relabelled as this run's. The walk
//! reads one hop at a time, so it establishes ancestry across a sequence of
//! reads rather than one atomic snapshot; see that constructor's note for the
//! window this leaves. `Session` is
//! the dedicated proof-harness scope: it coincides with the owned benchmark
//! tree only when the caller's launcher created the session; an interactive process shares its login
//! session, whose unrelated
//! members would then be counted — kernel membership is not proof of
//! ownership. Member identity is revalidated around each read so a recycled
//! PID or a mid-scan reparenting is never misattributed, and unavailable
//! fields stay unavailable rather than becoming zero. Only `stat`, `status`,
//! and `smaps_rollup` are read — never `cmdline` or `environ`. Sampling is off
//! the hot path; keep it disabled for latency gates.

use std::io;
#[cfg(target_os = "linux")]
use std::io::{Read, Write};
#[cfg(target_os = "linux")]
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Memory values reported by the kernel, in KiB (the proc interface spells this `kB`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcessMemorySnapshot {
    /// Current resident pages from the same smaps rollup as PSS.
    pub rss_kib: Option<u64>,
    /// Proportional share of resident pages, including shared mappings.
    pub pss_kib: Option<u64>,
    /// Proportional anonymous pages, when exposed by this kernel.
    pub pss_anon_kib: Option<u64>,
    /// Proportional file-backed pages, when exposed by this kernel.
    pub pss_file_kib: Option<u64>,
    /// Proportional shared-memory pages, when exposed by this kernel.
    pub pss_shmem_kib: Option<u64>,
    /// Clean private resident pages.
    pub private_clean_kib: Option<u64>,
    /// Dirty private resident pages.
    pub private_dirty_kib: Option<u64>,
    /// Kernel-maintained peak RSS, not peak PSS.
    pub peak_rss_kib: Option<u64>,
}

impl ProcessMemorySnapshot {
    /// Parse supplied proc documents, rejecting ambiguous or malformed known fields.
    pub fn parse_linux(status: &str, smaps_rollup: &str) -> io::Result<Self> {
        Ok(Self {
            rss_kib: kib_field(smaps_rollup, "Rss")?,
            pss_kib: kib_field(smaps_rollup, "Pss")?,
            pss_anon_kib: kib_field(smaps_rollup, "Pss_Anon")?,
            pss_file_kib: kib_field(smaps_rollup, "Pss_File")?,
            pss_shmem_kib: kib_field(smaps_rollup, "Pss_Shmem")?,
            private_clean_kib: kib_field(smaps_rollup, "Private_Clean")?,
            private_dirty_kib: kib_field(smaps_rollup, "Private_Dirty")?,
            peak_rss_kib: kib_field(status, "VmHWM")?,
        })
    }

    /// Read this process without treating unavailable PSS as zero.
    pub fn read_current() -> io::Result<Self> {
        Self::read_pid(std::process::id())
    }

    /// Read one numeric process identity. Callers own process-tree membership and
    /// lifetime; an exited process returns an error rather than an empty sample.
    #[cfg(target_os = "linux")]
    pub fn read_pid(pid: u32) -> io::Result<Self> {
        read_pid_in(Path::new("/proc"), pid)
    }

    /// Other platforms report unsupported rather than inventing proportional data.
    #[cfg(not(target_os = "linux"))]
    pub fn read_pid(_pid: u32) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Linux smaps rollup is unavailable on this platform",
        ))
    }
}

/// Reset this process's kernel peak-RSS watermark (`VmHWM`) to its current RSS.
///
/// Linux exposes the reset as `/proc/<pid>/clear_refs` value `5` (since 4.0).
/// An instrument that wants a peak attributable to the region it measures
/// resets the watermark when the region opens and reads `VmHWM` when it closes.
/// Without the reset, `VmHWM` covers the whole process lifetime and is not this
/// region's peak; the reset is what makes the reading attributable, and it costs
/// one syscall at each boundary rather than anything per allocation.
///
/// The reading still includes baseline resident memory (pages already resident
/// when the region opened) and every thread in the process, because the kernel
/// watermark is whole-process. It does see `mmap`, thread stacks and allocator
/// arenas, which an allocator-level counter cannot.
///
/// # Errors
///
/// Reports the open/write failure, and `io::ErrorKind::Unsupported` off Linux,
/// so a caller can label the reading not collected instead of presenting a
/// lifetime watermark as this region's peak.
#[cfg(target_os = "linux")]
pub fn reset_peak_rss() -> io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open("/proc/self/clear_refs")?;
    file.write_all(b"5\n")
}

/// Reset is a Linux `/proc` operation; other platforms report unsupported.
#[cfg(not(target_os = "linux"))]
pub fn reset_peak_rss() -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "resetting the kernel peak-RSS watermark requires Linux /proc/self/clear_refs",
    ))
}

/// This process's kernel peak-RSS watermark (`VmHWM`) in bytes.
///
/// `Ok(None)` means the kernel did not report `VmHWM`; an error means the read
/// failed. Neither is a measured zero, and neither may be reported as one.
///
/// # Errors
///
/// Propagates the bounded `/proc/self/status` read failure, and reports
/// unsupported off Linux.
#[cfg(target_os = "linux")]
pub fn read_peak_rss_bytes() -> io::Result<Option<u64>> {
    let status = document_in(Path::new("/proc"), std::process::id(), "status")?;
    peak_rss_bytes_from_status(&status)
}

/// The peak-RSS watermark is a Linux `/proc` field.
#[cfg(not(target_os = "linux"))]
pub fn read_peak_rss_bytes() -> io::Result<Option<u64>> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "the kernel peak-RSS watermark requires Linux /proc/<pid>/status",
    ))
}

/// Peak-RSS bytes from one `/proc/<pid>/status` document.
///
/// The kernel reports `VmHWM` in `kB`; this converts it to bytes and reuses the
/// shared field parser, so a duplicate or malformed line is an error rather than
/// a silently chosen number.
///
/// # Errors
///
/// Returns [`io::ErrorKind::InvalidData`] for a malformed or duplicated field.
#[cfg(any(target_os = "linux", test))]
pub fn peak_rss_bytes_from_status(status: &str) -> io::Result<Option<u64>> {
    Ok(kib_field(status, "VmHWM")?.map(|kib| kib.saturating_mul(1024)))
}

/// Scope selector for one scoped process-memory sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ProcessMemoryScope {
    /// Every process in this kernel session. The native engine starts its own
    /// process GROUP but inherits the session, so its workers are included;
    /// descendants that created a new session are not claimed. This is the
    /// dedicated proof-harness scope: the caller's launcher must have created
    /// the session (the proof runner does), because an interactive process
    /// shares its login session, where this scope also counts unrelated
    /// processes. Never the live default.
    Session(u32),
    /// The process tree rooted at one identified process: membership follows
    /// the `/proc` PPID chain, so descendants are owned whether or not they
    /// created a new session, and unrelated same-session processes are never
    /// counted. The root is established by identity; an absent or mismatched
    /// root fails the read rather than degrading to a session or empty-tree
    /// aggregate. This is the production owned scope.
    ///
    /// The read accepts any live root, so it is a generic measurement API;
    /// admit a foreign anchor through
    /// [`ProcessMemoryScope::owned_tree_rooted_at`], which also requires the
    /// root to be reached as an ancestor of the caller.
    OwnedTree {
        /// Root process id, valid only together with `root_start_ticks`.
        root_pid: u32,
        /// Kernel start ticks of the root process instance, revalidated
        /// before and after the member scan so a recycled or exited root
        /// fails the read instead of silently narrowing the tree.
        root_start_ticks: u64,
    },
}

impl std::fmt::Display for ProcessMemoryScope {
    /// The verbatim scope label for diagnostics: producers and renderers share
    /// this one spelling.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Session(session) => write!(formatter, "session {session}"),
            Self::OwnedTree {
                root_pid,
                root_start_ticks,
            } => write!(
                formatter,
                "owned tree rooted at pid {root_pid} (start {root_start_ticks})"
            ),
        }
    }
}

impl ProcessMemoryScope {
    /// Scope of the current process's own kernel session, owned or not; see
    /// [`Session`](Self::Session) for the ownership precondition before
    /// attributing the sample to the benchmark. Production self-coverage uses
    /// [`for_current_tree`](Self::for_current_tree) instead.
    #[cfg(target_os = "linux")]
    pub fn for_current_session() -> io::Result<Self> {
        // SAFETY: `getsid` has no memory-safety preconditions.
        let session = unsafe { libc::getsid(0) };
        if session < 0 {
            return Err(io::Error::last_os_error());
        }
        u32::try_from(session)
            .map(Self::Session)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
    }

    /// Other platforms report unsupported rather than inventing a session.
    #[cfg(not(target_os = "linux"))]
    pub fn for_current_session() -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Linux process sessions are unavailable on this platform",
        ))
    }

    /// Owned tree rooted at the current process, pinned by its own start
    /// ticks from `/proc/self/stat`.
    #[cfg(target_os = "linux")]
    pub fn for_current_tree() -> io::Result<Self> {
        let pid = std::process::id();
        let stat = document_in(Path::new("/proc"), pid, "stat")?;
        let identity = parse_stat_identity(&stat)?;
        Ok(Self::OwnedTree {
            root_pid: pid,
            root_start_ticks: identity.start_ticks,
        })
    }

    /// Other platforms report unsupported rather than inventing a tree.
    #[cfg(not(target_os = "linux"))]
    pub fn for_current_tree() -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Linux process trees are unavailable on this platform",
        ))
    }

    /// Maximum ancestor hops walked while validating a foreign anchor. The
    /// bound keeps one validation read bounded and terminating; exceeding it
    /// refuses the anchor rather than continuing the walk.
    #[cfg(target_os = "linux")]
    const MAX_ANCESTOR_HOPS: usize = 64;

    /// Owned tree rooted at another process, admitted only when the kernel
    /// confirms the anchor's instance identity *and* the walk from this process
    /// reaches `root_pid`.
    ///
    /// This is the production custody path for a foreign anchor: the native
    /// parent's identity, carried to the engine child that samples the run's
    /// owned tree. The explicit-root read measures any live root by design, so
    /// a producer that hands it an unvalidated anchor can publish an unrelated
    /// subtree as this run's owned tree; this constructor requires the anchor to
    /// be reached from the caller instead, and refuses rather than narrowing or
    /// substituting a scope.
    ///
    /// The walk reads one hop at a time, so it establishes ancestry across a
    /// sequence of reads, not one atomic snapshot, and it is not a proof of
    /// instantaneous ancestry. Two windows follow from that: a hop reparented or
    /// whose pid is reused between two reads can splice a chain that never held
    /// together, and a caller reparented out between this construction and the
    /// sample is not re-checked by the sample, which revalidates only the root's
    /// identity around its member scan. Both need the caller or a hop to be
    /// reparented or its pid reused within a few `/proc` reads, and neither lets
    /// the walk accept a root that owns nothing, because acceptance requires a
    /// read in which the root is reached with its pinned identity.
    ///
    /// Ancestry is established here, at construction; the sample itself
    /// revalidates the root's identity before and after its member scan.
    #[cfg(target_os = "linux")]
    pub fn owned_tree_rooted_at(root_pid: u32, root_start_ticks: u64) -> io::Result<Self> {
        Self::owned_tree_rooted_at_in(
            Path::new("/proc"),
            std::process::id(),
            root_pid,
            root_start_ticks,
        )
    }

    /// Other platforms report unsupported rather than inventing a tree.
    #[cfg(not(target_os = "linux"))]
    pub fn owned_tree_rooted_at(_root_pid: u32, _root_start_ticks: u64) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Linux process trees are unavailable on this platform",
        ))
    }

    /// Validate one foreign anchor against `caller_pid`'s ancestry under an
    /// explicit `/proc` root, so the walk is exercisable against a fixture.
    /// Private: the caller identity is a fact about this process, never a
    /// caller-supplied one.
    #[cfg(target_os = "linux")]
    fn owned_tree_rooted_at_in(
        proc_root: &Path,
        caller_pid: u32,
        root_pid: u32,
        root_start_ticks: u64,
    ) -> io::Result<Self> {
        // The scheduler is not a process; pid 0 would anchor on nothing.
        if root_pid == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "owned tree root pid 0 is not a process",
            ));
        }
        let root = match stat_identity_in(proc_root, root_pid) {
            Ok(identity) => identity,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("owned tree root pid {root_pid} absent"),
                ));
            }
            Err(error) => return Err(error),
        };
        if root.start_ticks != root_start_ticks {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("owned tree root pid {root_pid} identity mismatch"),
            ));
        }
        // Walk this process's own ancestry. The anchor is accepted only when
        // it is reached with the same instance identity, so an unrelated
        // subtree is refused; the chain is read hop by hop, so this is not an
        // atomic snapshot of the ancestry (see the constructor's note).
        let not_an_ancestor = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "owned tree root pid {root_pid} is not a verifiable ancestor of this process"
                ),
            )
        };
        let mut pid = caller_pid;
        for _ in 0..=Self::MAX_ANCESTOR_HOPS {
            let identity = match stat_identity_in(proc_root, pid) {
                Ok(identity) => identity,
                // An ancestor that exited (or was never present) ends the
                // walk: ancestry cannot be established.
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    return Err(not_an_ancestor());
                }
                Err(error) => return Err(error),
            };
            if pid == root_pid && identity.start_ticks == root_start_ticks {
                return Ok(Self::OwnedTree {
                    root_pid,
                    root_start_ticks,
                });
            }
            // A self-parented process, or one whose parent is the kernel's
            // parentless sentinel, ends the walk.
            if identity.ppid == pid || identity.ppid == 0 {
                return Err(not_an_ancestor());
            }
            pid = identity.ppid;
        }
        Err(not_an_ancestor())
    }
}

/// One member of a scoped sample, identified beyond its numeric PID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopedProcessMemory {
    /// Numeric process id, valid only together with `start_ticks`.
    pub pid: u32,
    /// Kernel start ticks identifying this PID instance; revalidated around
    /// the read so a recycled PID is never misattributed.
    pub start_ticks: u64,
    /// The member's own snapshot; fields the kernel did not expose stay `None`.
    pub memory: ProcessMemorySnapshot,
}

/// One member failure from a scoped read. Kept bounded; the sample is marked
/// incomplete regardless of how many failures were retained.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopedMemoryError {
    /// Process whose read or identity revalidation failed.
    pub pid: u32,
    /// Why the member could not be sampled.
    pub error: String,
}

/// Summable fields of one scoped sample, in KiB. Each field is `Some` only
/// when the sample is complete and every member exposed it; unavailable
/// fields stay `None` and are never zero-filled or inferred from another
/// field. `peak_rss_kib` is intentionally absent: a per-process kernel peak
/// is not summable.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopedMemoryTotals {
    /// Sum of member RSS, including shared pages; not physical attribution.
    pub rss_kib: Option<u64>,
    /// Sum of member PSS; proportional physical-memory attribution.
    pub pss_kib: Option<u64>,
    /// Sum of member proportional anonymous pages.
    pub pss_anon_kib: Option<u64>,
    /// Sum of member proportional file-backed pages.
    pub pss_file_kib: Option<u64>,
    /// Sum of member proportional shared-memory pages.
    pub pss_shmem_kib: Option<u64>,
    /// Sum of member clean private resident pages.
    pub private_clean_kib: Option<u64>,
    /// Sum of member dirty private resident pages.
    pub private_dirty_kib: Option<u64>,
}

#[cfg(target_os = "linux")]
impl ScopedMemoryTotals {
    /// Sum one field across members, staying `None` when any member lacks it
    /// or the total overflows rather than wrapping into a wrong value.
    fn sum_field(
        members: &[ScopedProcessMemory],
        field: fn(&ProcessMemorySnapshot) -> Option<u64>,
    ) -> Option<u64> {
        members.iter().try_fold(0u64, |total, member| {
            field(&member.memory).and_then(|value| total.checked_add(value))
        })
    }

    fn sum(members: &[ScopedProcessMemory]) -> Self {
        Self {
            rss_kib: Self::sum_field(members, |memory| memory.rss_kib),
            pss_kib: Self::sum_field(members, |memory| memory.pss_kib),
            pss_anon_kib: Self::sum_field(members, |memory| memory.pss_anon_kib),
            pss_file_kib: Self::sum_field(members, |memory| memory.pss_file_kib),
            pss_shmem_kib: Self::sum_field(members, |memory| memory.pss_shmem_kib),
            private_clean_kib: Self::sum_field(members, |memory| memory.private_clean_kib),
            private_dirty_kib: Self::sum_field(members, |memory| memory.private_dirty_kib),
        }
    }
}

/// One point-in-time sample of every process in a scope. PSS totals attribute
/// proportional physical memory; RSS totals include shared pages and are not
/// physical attribution. Callers own sampling cadence and peak tracking; a
/// sampled peak is never a kernel high-water mark.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopedMemorySample {
    /// The scope this sample claimed.
    pub scope: ProcessMemoryScope,
    /// Members in ascending PID order for deterministic output.
    pub members: Vec<ScopedProcessMemory>,
    /// Per-field sums over members, each `None` unless the sample is complete
    /// and every member exposed that field.
    pub totals: ScopedMemoryTotals,
    /// Member failures, bounded; see `ScopedMemoryError`.
    pub errors: Vec<ScopedMemoryError>,
    /// Processes whose membership could not be determined during the scan.
    pub membership_scan_errors: u64,
    /// True only with at least one member and zero member or scan failures;
    /// an incomplete sample reports every total as unavailable.
    pub complete: bool,
}

impl ScopedMemorySample {
    /// Maximum retained member errors; further failures still mark the sample
    /// incomplete but are not listed.
    #[cfg(target_os = "linux")]
    const MAX_ERRORS: usize = 32;

    /// Sample every process in the scope once.
    #[cfg(target_os = "linux")]
    pub fn read(scope: ProcessMemoryScope) -> io::Result<Self> {
        Self::read_in(Path::new("/proc"), scope)
    }

    /// Other platforms report unsupported rather than inventing proportional data.
    #[cfg(not(target_os = "linux"))]
    pub fn read(_scope: ProcessMemoryScope) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Linux smaps rollup is unavailable on this platform",
        ))
    }

    #[cfg(target_os = "linux")]
    fn read_in(proc_root: &Path, scope: ProcessMemoryScope) -> io::Result<Self> {
        match scope {
            ProcessMemoryScope::Session(session_id) => {
                Self::read_session_in(proc_root, scope, session_id)
            }
            ProcessMemoryScope::OwnedTree {
                root_pid,
                root_start_ticks,
            } => Self::read_owned_tree_in(proc_root, scope, root_pid, root_start_ticks),
        }
    }

    /// Sample every process in one kernel session.
    #[cfg(target_os = "linux")]
    fn read_session_in(
        proc_root: &Path,
        scope: ProcessMemoryScope,
        session_id: u32,
    ) -> io::Result<Self> {
        let mut pids = Vec::new();
        for entry in std::fs::read_dir(proc_root)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if name.is_empty() || !name.bytes().all(|byte| byte.is_ascii_digit()) {
                continue;
            }
            let Ok(pid) = name.parse::<u32>() else {
                continue;
            };
            pids.push(pid);
        }
        pids.sort_unstable();
        let mut members = Vec::new();
        let mut errors = Vec::new();
        let mut membership_scan_errors = 0u64;
        for pid in pids {
            let stat = match document_in(proc_root, pid, "stat") {
                Ok(stat) => stat,
                // The process exited between listing and reading; it is simply
                // gone rather than a failure.
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(_) => {
                    membership_scan_errors += 1;
                    continue;
                }
            };
            let identity = match parse_stat_identity(&stat) {
                Ok(identity) => identity,
                Err(_) => {
                    membership_scan_errors += 1;
                    continue;
                }
            };
            if identity.session != session_id {
                continue;
            }
            let read = read_pid_in(proc_root, pid).and_then(|memory| {
                let stat = document_in(proc_root, pid, "stat")?;
                let revalidated = parse_stat_identity(&stat)?;
                if revalidated.session != identity.session
                    || revalidated.start_ticks != identity.start_ticks
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "process identity changed during sample",
                    ));
                }
                Ok(memory)
            });
            match read {
                Ok(memory) => members.push(ScopedProcessMemory {
                    pid,
                    start_ticks: identity.start_ticks,
                    memory,
                }),
                Err(error) => {
                    if errors.len() < Self::MAX_ERRORS {
                        errors.push(ScopedMemoryError {
                            pid,
                            error: error.to_string(),
                        });
                    }
                }
            }
        }
        Ok(Self::aggregate(
            scope,
            members,
            errors,
            membership_scan_errors,
        ))
    }

    /// Sample the process tree rooted at one identified process. Membership
    /// follows the PPID chain from a single enumeration; the root's identity
    /// is validated before and after the member reads, and each member's
    /// identity (start ticks and parent) is revalidated around its own read,
    /// so a recycled PID or a mid-scan reparenting is an error rather than a
    /// silently wrong tree. A root that cannot be established fails the read:
    /// there is no session or empty-tree fallback.
    #[cfg(target_os = "linux")]
    fn read_owned_tree_in(
        proc_root: &Path,
        scope: ProcessMemoryScope,
        root_pid: u32,
        root_start_ticks: u64,
    ) -> io::Result<Self> {
        let mut identities = std::collections::BTreeMap::new();
        let mut membership_scan_errors = 0u64;
        for entry in std::fs::read_dir(proc_root)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if name.is_empty() || !name.bytes().all(|byte| byte.is_ascii_digit()) {
                continue;
            }
            let Ok(pid) = name.parse::<u32>() else {
                continue;
            };
            match document_in(proc_root, pid, "stat") {
                Ok(stat) => match parse_stat_identity(&stat) {
                    Ok(identity) => {
                        identities.insert(pid, identity);
                    }
                    Err(_) => membership_scan_errors += 1,
                },
                // The process exited between listing and reading; it is simply
                // gone rather than a failure.
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(_) => membership_scan_errors += 1,
            }
        }
        let Some(root) = identities.get(&root_pid) else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("owned tree root pid {root_pid} absent"),
            ));
        };
        if root.start_ticks != root_start_ticks {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("owned tree root pid {root_pid} identity mismatch"),
            ));
        }
        // Transitive descendants through the PPID snapshot. Each process has
        // exactly one parent and self-loops are dropped, and each adjacency
        // list is consumed at most once, so the walk terminates; a descendant
        // that called setsid stays a member, while an unrelated same-session
        // process is never visited.
        let mut children: std::collections::BTreeMap<u32, Vec<u32>> =
            std::collections::BTreeMap::new();
        for (&pid, identity) in &identities {
            if pid != identity.ppid {
                children.entry(identity.ppid).or_default().push(pid);
            }
        }
        let mut member_pids = vec![root_pid];
        let mut frontier = vec![root_pid];
        while let Some(parent) = frontier.pop() {
            if let Some(child_pids) = children.remove(&parent) {
                for &pid in &child_pids {
                    member_pids.push(pid);
                    frontier.push(pid);
                }
            }
        }
        member_pids.sort_unstable();
        member_pids.dedup();
        let mut members = Vec::new();
        let mut errors = Vec::new();
        for pid in member_pids {
            let identity = &identities[&pid];
            let read = read_pid_in(proc_root, pid).and_then(|memory| {
                let stat = document_in(proc_root, pid, "stat")?;
                let revalidated = parse_stat_identity(&stat)?;
                // Start ticks catch a recycled PID; a changed parent means the
                // process was reparented out of the scanned tree. Session is
                // not revalidated: a member that called setsid is still owned.
                if revalidated.start_ticks != identity.start_ticks
                    || revalidated.ppid != identity.ppid
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "process identity changed during sample",
                    ));
                }
                Ok(memory)
            });
            match read {
                Ok(memory) => members.push(ScopedProcessMemory {
                    pid,
                    start_ticks: identity.start_ticks,
                    memory,
                }),
                Err(error) => {
                    if errors.len() < Self::MAX_ERRORS {
                        errors.push(ScopedMemoryError {
                            pid,
                            error: error.to_string(),
                        });
                    }
                }
            }
        }
        // The scope anchor must survive the scan unchanged: a root that exited
        // or was recycled mid-sample voids the tree claim entirely.
        let stat = document_in(proc_root, root_pid, "stat")?;
        if parse_stat_identity(&stat)?.start_ticks != root_start_ticks {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("owned tree root pid {root_pid} identity changed during sample"),
            ));
        }
        Ok(Self::aggregate(
            scope,
            members,
            errors,
            membership_scan_errors,
        ))
    }

    /// Compute completeness and totals from already-collected members: any
    /// member or scan failure, or an empty scope, leaves every total
    /// unavailable rather than partially summed.
    #[cfg(target_os = "linux")]
    fn aggregate(
        scope: ProcessMemoryScope,
        members: Vec<ScopedProcessMemory>,
        errors: Vec<ScopedMemoryError>,
        membership_scan_errors: u64,
    ) -> Self {
        let complete = !members.is_empty() && errors.is_empty() && membership_scan_errors == 0;
        let totals = if complete {
            ScopedMemoryTotals::sum(&members)
        } else {
            ScopedMemoryTotals::default()
        };
        Self {
            scope,
            members,
            totals,
            errors,
            membership_scan_errors,
            complete,
        }
    }
}

/// Bounded read of one process document, refusing oversized or non-UTF-8 content.
#[cfg(target_os = "linux")]
fn document_in(proc_root: &Path, pid: u32, name: &str) -> io::Result<String> {
    use std::os::unix::fs::OpenOptionsExt;

    const LIMIT: u64 = 64 * 1024;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(proc_root.join(pid.to_string()).join(name))?;
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "process memory document exceeds limit",
        ));
    }
    String::from_utf8(bytes).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

/// Identity fields of one `/proc/<pid>/stat`, or the read/parse failure.
#[cfg(target_os = "linux")]
fn stat_identity_in(proc_root: &Path, pid: u32) -> io::Result<ProcStatIdentity> {
    parse_stat_identity(&document_in(proc_root, pid, "stat")?)
}

#[cfg(target_os = "linux")]
fn read_pid_in(proc_root: &Path, pid: u32) -> io::Result<ProcessMemorySnapshot> {
    let status = document_in(proc_root, pid, "status")?;
    let smaps = document_in(proc_root, pid, "smaps_rollup")?;
    let snapshot = ProcessMemorySnapshot::parse_linux(&status, &smaps)?;
    if snapshot.pss_kib.is_none() || snapshot.rss_kib.is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "process memory rollup omitted RSS or PSS",
        ));
    }
    Ok(snapshot)
}

/// Identity and membership fields of one `/proc/<pid>/stat` document.
#[cfg(target_os = "linux")]
#[derive(Debug)]
struct ProcStatIdentity {
    /// Parent process id; the membership edge of an owned-tree walk. Zero for
    /// a parentless process.
    ppid: u32,
    /// Kernel session id.
    session: u32,
    /// Kernel start ticks identifying this PID instance.
    start_ticks: u64,
}

/// Parse the identity fields of one `/proc/<pid>/stat` document without
/// interpreting the parenthesized command name, which may itself contain
/// spaces and parentheses.
#[cfg(target_os = "linux")]
fn parse_stat_identity(document: &str) -> io::Result<ProcStatIdentity> {
    fn invalid(reason: &str) -> io::Error {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("malformed process stat: {reason}"),
        )
    }

    let Some(index) = document.rfind(") ") else {
        return Err(invalid("missing command-name terminator"));
    };
    let fields: Vec<&str> = document[index + 2..].split_whitespace().collect();
    if fields.len() < 20 {
        return Err(invalid("too few fields"));
    }
    let ppid = fields[1]
        .parse::<u32>()
        .ok()
        .filter(|parent| *parent < (1u32 << 31))
        .ok_or_else(|| invalid("invalid parent pid"))?;
    let session_id = fields[3]
        .parse::<u32>()
        .ok()
        .filter(|session| *session < (1u32 << 31))
        .ok_or_else(|| invalid("invalid session id"))?;
    let start_ticks = fields[19]
        .parse::<u64>()
        .map_err(|_| invalid("invalid start ticks"))?;
    Ok(ProcStatIdentity {
        ppid,
        session: session_id,
        start_ticks,
    })
}

fn kib_field(document: &str, name: &str) -> io::Result<Option<u64>> {
    let mut found = None;
    for line in document.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if key != name {
            continue;
        }
        let mut fields = value.split_whitespace();
        let number = fields.next().and_then(|number| number.parse::<u64>().ok());
        if found.is_some()
            || number.is_none()
            || fields.next() != Some("kB")
            || fields.next().is_some()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid or duplicate {name} process memory field"),
            ));
        }
        found = number;
    }
    Ok(found)
}

/// The kernel identity of one live process instance.
///
/// `pid` alone can be reused; `start_ticks` pins the instance within a boot and
/// `boot_id` pins the boot. Equal identities name the same process instance.
/// This is an observation, not an authority: a caller that receives one from
/// another process must compare it with its own kernel observation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelProcessIdentity {
    /// Native process identifier.
    pub pid: u32,
    /// Canonical lowercase `/proc/sys/kernel/random/boot_id`.
    pub boot_id: String,
    /// Kernel start ticks of this PID instance in that boot (`stat` field 22).
    pub start_ticks: u64,
}

impl KernelProcessIdentity {
    /// Observe `pid`'s identity from `/proc` with bounded, no-follow reads.
    ///
    /// # Errors
    ///
    /// Fails when the process is gone, a document is malformed or oversized,
    /// or the platform has no `/proc` process identity.
    #[cfg(target_os = "linux")]
    pub fn observe(pid: u32) -> io::Result<Self> {
        let identity = stat_identity_in(Path::new("/proc"), pid)?;
        Ok(Self {
            pid,
            boot_id: read_boot_id()?,
            start_ticks: identity.start_ticks,
        })
    }

    /// Other platforms report unsupported rather than inventing an identity.
    ///
    /// # Errors
    ///
    /// Always.
    #[cfg(not(target_os = "linux"))]
    pub fn observe(_pid: u32) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "kernel process identity requires Linux /proc",
        ))
    }

    /// Observe this process's own identity.
    ///
    /// # Errors
    ///
    /// As [`Self::observe`].
    pub fn current() -> io::Result<Self> {
        Self::observe(std::process::id())
    }
}

/// Bounded read of the kernel boot identifier, validated as a canonical UUID.
#[cfg(target_os = "linux")]
fn read_boot_id() -> io::Result<String> {
    use std::os::unix::fs::OpenOptionsExt;

    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open("/proc/sys/kernel/random/boot_id")?;
    let mut bytes = Vec::new();
    file.take(64).read_to_end(&mut bytes)?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?
        .trim_end_matches('\n');
    parse_boot_id(text)
}

/// Accept only the kernel's canonical lowercase 8-4-4-4-12 hexadecimal form.
#[cfg(target_os = "linux")]
fn parse_boot_id(text: &str) -> io::Result<String> {
    let is_canonical = text.len() == 36
        && text.char_indices().all(|(index, character)| match index {
            8 | 13 | 18 | 23 => character == '-',
            _ => matches!(character, '0'..='9' | 'a'..='f'),
        });
    if is_canonical {
        Ok(text.to_owned())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "malformed kernel boot id",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn kernel_identity_is_stable_for_this_process_and_rejects_malformed_boot_ids() {
        let first = KernelProcessIdentity::current().unwrap();
        assert_eq!(first, KernelProcessIdentity::current().unwrap());
        assert_eq!(first.pid, std::process::id());
        assert!(parse_boot_id(&first.boot_id).is_ok());
        assert!(parse_boot_id("not-a-boot-id").is_err());
        assert!(parse_boot_id("0123456789abcdef0123456789abcdef0123").is_err());
        assert!(parse_boot_id("0123ABCD-0123-0123-0123-0123456789ab").is_err());
    }

    #[test]
    fn peak_rss_bytes_converts_kib_and_rejects_malformed_fields() {
        assert_eq!(
            peak_rss_bytes_from_status("VmHWM: 1000 kB\n").unwrap(),
            Some(1_024_000)
        );
        // An absent field is not a measured zero.
        assert_eq!(peak_rss_bytes_from_status("").unwrap(), None);
        assert!(peak_rss_bytes_from_status("VmHWM: 1000 MB\n").is_err());
        assert!(peak_rss_bytes_from_status("VmHWM: 1 kB\nVmHWM: 2 kB\n").is_err());
    }

    /// The reset and read are one syscall each at the region boundaries; this
    /// pins that both really work on the platform the instrument measures on.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_kernel_watermark_can_be_reset_and_read_in_bytes() {
        reset_peak_rss().expect("this process may reset its own peak-RSS watermark");
        let bytes = read_peak_rss_bytes()
            .expect("this process may read its own status")
            .expect("Linux reports VmHWM in status");
        assert!(
            bytes > 0,
            "a running process has resident memory, so the watermark cannot be zero"
        );
    }

    #[test]
    fn proportional_memory_is_distinct_from_peak_rss() {
        let snapshot = ProcessMemorySnapshot::parse_linux(
            "VmHWM: 1000 kB\nVmRSS: 900 kB\n",
            "Rss: 800 kB\nPss: 500 kB\nPss_Anon: 300 kB\nPss_File: 150 kB\nPss_Shmem: 50 kB\nPrivate_Dirty: 299 kB\n",
        ).unwrap();
        assert_eq!(snapshot.peak_rss_kib, Some(1000));
        assert_eq!(snapshot.rss_kib, Some(800));
        assert_eq!(snapshot.pss_kib, Some(500));
        assert_eq!(snapshot.pss_anon_kib, Some(300));
        assert_eq!(snapshot.pss_file_kib, Some(150));
        assert_eq!(snapshot.pss_shmem_kib, Some(50));
        assert_eq!(snapshot.private_clean_kib, None);
    }

    #[test]
    fn missing_values_stay_missing_and_invalid_units_fail() {
        assert_eq!(
            ProcessMemorySnapshot::parse_linux("", "").unwrap(),
            ProcessMemorySnapshot::default()
        );
        for bad in [
            "Pss: 1 MB",
            "Pss: -1 kB",
            "Pss: 1",
            "Pss: 1 kB extra",
            "Pss: 1 kB\nPss: 2 kB",
        ] {
            assert!(
                ProcessMemorySnapshot::parse_linux("", bad).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn current_process_has_real_pss() {
        let snapshot = ProcessMemorySnapshot::read_current().unwrap();
        assert!(snapshot.pss_kib.is_some_and(|value| value > 0));
        assert!(
            snapshot
                .rss_kib
                .is_some_and(|rss| rss >= snapshot.pss_kib.unwrap())
        );
    }

    #[cfg(target_os = "linux")]
    fn member(
        pid: u32,
        rss: Option<u64>,
        pss: Option<u64>,
        pss_file: Option<u64>,
    ) -> ScopedProcessMemory {
        ScopedProcessMemory {
            pid,
            start_ticks: u64::from(pid) * 10,
            memory: ProcessMemorySnapshot {
                rss_kib: rss,
                pss_kib: pss,
                pss_file_kib: pss_file,
                ..ProcessMemorySnapshot::default()
            },
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn stat_identity_skips_parenthesized_command() {
        let identity = parse_stat_identity(
            "1234 (weird ) name) S 1 2 42 0 -1 4194304 100 0 0 0 5 3 0 0 20 0 1 0 98765 1 1\n",
        )
        .unwrap();
        assert_eq!(identity.ppid, 1);
        assert_eq!((identity.session, identity.start_ticks), (42, 98765));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn malformed_stat_identity_fails() {
        for bad in [
            // Too few fields after the command name.
            "1234 (cmd) S 1 2",
            // No command-name terminator at all.
            "no terminator here",
            // Session id outside the kernel's 31-bit range.
            "1234 (cmd) S 1 2 2147483648 0 -1 4194304 100 0 0 0 5 3 0 0 20 0 1 0 98765 1 1",
            // Start ticks overflow u64.
            "1234 (cmd) S 1 2 7 0 -1 4194304 100 0 0 0 5 3 0 0 20 0 1 0 18446744073709551616 1 1",
            // Non-numeric start ticks.
            "1234 (cmd) S 1 2 7 0 -1 4194304 100 0 0 0 5 3 0 0 20 0 1 0 zz 1 1",
        ] {
            assert!(parse_stat_identity(bad).is_err(), "{bad}");
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn scoped_totals_never_invent_unavailable_fields() {
        let scope = ProcessMemoryScope::Session(7);
        // A complete sample sums each field independently; a field one member
        // does not expose stays unavailable rather than zero.
        let sample = ScopedMemorySample::aggregate(
            scope,
            vec![
                member(100, Some(800), Some(500), Some(150)),
                member(200, Some(400), Some(300), None),
            ],
            Vec::new(),
            0,
        );
        assert!(sample.complete);
        assert_eq!(sample.totals.rss_kib, Some(1200));
        assert_eq!(sample.totals.pss_kib, Some(800));
        assert_eq!(sample.totals.pss_file_kib, None);
        // Missing PSS is never inferred from RSS.
        let sample = ScopedMemorySample::aggregate(
            scope,
            vec![
                member(100, Some(800), None, Some(150)),
                member(200, Some(400), Some(300), Some(50)),
            ],
            Vec::new(),
            0,
        );
        assert_eq!(sample.totals.pss_kib, None);
        assert_eq!(sample.totals.rss_kib, Some(1200));
        // An overflowing total stays unavailable rather than wrapping.
        let sample = ScopedMemorySample::aggregate(
            scope,
            vec![
                member(1, Some(u64::MAX), Some(1), None),
                member(2, Some(1), Some(1), None),
            ],
            Vec::new(),
            0,
        );
        assert_eq!(sample.totals.rss_kib, None);
        assert_eq!(sample.totals.pss_kib, Some(2));
        // Any member or scan failure marks the sample incomplete and every
        // total unavailable rather than partially summed.
        for (errors, scan_errors) in [
            (
                vec![ScopedMemoryError {
                    pid: 9,
                    error: "boom".to_owned(),
                }],
                0,
            ),
            (Vec::new(), 1),
        ] {
            let sample = ScopedMemorySample::aggregate(
                scope,
                vec![member(100, Some(800), Some(500), Some(150))],
                errors,
                scan_errors,
            );
            assert!(!sample.complete);
            assert_eq!(sample.totals, ScopedMemoryTotals::default());
        }
        // An empty scope is incomplete, not a zero sample.
        let sample = ScopedMemorySample::aggregate(scope, Vec::new(), Vec::new(), 0);
        assert!(!sample.complete);
        assert_eq!(sample.totals, ScopedMemoryTotals::default());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn scoped_read_filters_session_and_preserves_availability() {
        use std::fs;

        let root = tempfile::tempdir().unwrap();
        let write = |pid: u32, name: &str, contents: &str| {
            fs::create_dir_all(root.path().join(pid.to_string())).unwrap();
            fs::write(root.path().join(pid.to_string()).join(name), contents).unwrap();
        };
        write(
            100,
            "stat",
            "100 (aiperf) S 1 2 7 0 -1 4194304 100 0 0 0 5 3 0 0 20 0 1 0 111 1 1\n",
        );
        write(100, "status", "VmHWM: 1000 kB\n");
        write(
            100,
            "smaps_rollup",
            "Rss: 800 kB\nPss: 500 kB\nPss_Anon: 300 kB\nPss_File: 150 kB\nPss_Shmem: 50 kB\nPrivate_Clean: 100 kB\nPrivate_Dirty: 200 kB\n",
        );
        // Same session, but this kernel does not expose Pss_File or the
        // private breakdown.
        write(
            200,
            "stat",
            "200 (aiperf) S 1 2 7 0 -1 4194304 100 0 0 0 5 3 0 0 20 0 1 0 222 1 1\n",
        );
        write(200, "status", "VmHWM: 900 kB\n");
        write(
            200,
            "smaps_rollup",
            "Rss: 400 kB\nPss: 300 kB\nPss_Anon: 250 kB\nPss_Shmem: 50 kB\n",
        );
        // A different session is never claimed.
        write(
            300,
            "stat",
            "300 (other) S 1 2 8 0 -1 4194304 100 0 0 0 5 3 0 0 20 0 1 0 333 1 1\n",
        );
        write(300, "status", "VmHWM: 5 kB\n");
        write(300, "smaps_rollup", "Rss: 4 kB\nPss: 4 kB\n");
        // Non-numeric entries are ignored.
        fs::create_dir_all(root.path().join("self")).unwrap();
        fs::write(root.path().join("version"), "x").unwrap();

        let sample =
            ScopedMemorySample::read_in(root.path(), ProcessMemoryScope::Session(7)).unwrap();
        assert!(sample.complete);
        assert_eq!(
            sample
                .members
                .iter()
                .map(|member| member.pid)
                .collect::<Vec<_>>(),
            vec![100, 200]
        );
        assert_eq!(sample.members[0].start_ticks, 111);
        assert_eq!(sample.members[0].memory.pss_anon_kib, Some(300));
        assert_eq!(sample.members[1].memory.pss_file_kib, None);
        assert_eq!(sample.totals.rss_kib, Some(1200));
        assert_eq!(sample.totals.pss_kib, Some(800));
        assert_eq!(sample.totals.pss_anon_kib, Some(550));
        assert_eq!(sample.totals.pss_file_kib, None);
        assert_eq!(sample.totals.pss_shmem_kib, Some(100));
        assert_eq!(sample.totals.private_clean_kib, None);
        assert_eq!(sample.totals.private_dirty_kib, None);

        // A scope with no members is incomplete, not zero.
        let empty =
            ScopedMemorySample::read_in(root.path(), ProcessMemoryScope::Session(99)).unwrap();
        assert!(!empty.complete);
        assert_eq!(empty.totals, ScopedMemoryTotals::default());

        // A member whose rollup omits PSS fails the sample: every total
        // becomes unavailable and no RSS value stands in for PSS.
        write(
            400,
            "stat",
            "400 (aiperf) S 1 2 7 0 -1 4194304 100 0 0 0 5 3 0 0 20 0 1 0 444 1 1\n",
        );
        write(400, "status", "VmHWM: 10 kB\n");
        write(400, "smaps_rollup", "Rss: 8 kB\n");
        let sample =
            ScopedMemorySample::read_in(root.path(), ProcessMemoryScope::Session(7)).unwrap();
        assert!(!sample.complete);
        assert_eq!(sample.totals, ScopedMemoryTotals::default());
        assert!(sample.errors.iter().any(|error| error.pid == 400));
        assert_eq!(sample.totals.pss_kib, None);
    }

    /// Write one fake `/proc/<pid>` member with the given identity fields and
    /// a minimal but complete memory rollup (100 KiB RSS, 50 KiB PSS, no
    /// breakdown fields).
    #[cfg(target_os = "linux")]
    fn write_proc(root: &std::path::Path, pid: u32, ppid: u32, session: u32, start_ticks: u64) {
        let directory = root.join(pid.to_string());
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("stat"),
            format!(
                "{pid} (aiperf) S {ppid} 2 {session} 0 -1 4194304 100 0 0 0 5 3 0 0 20 0 1 0 {start_ticks} 1 1\n"
            ),
        )
        .unwrap();
        std::fs::write(directory.join("status"), "VmHWM: 1000 kB\n").unwrap();
        std::fs::write(directory.join("smaps_rollup"), "Rss: 100 kB\nPss: 50 kB\n").unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn owned_tree_walks_the_ppid_chain_not_the_session() {
        let root = tempfile::tempdir().unwrap();
        write_proc(root.path(), 100, 1, 7, 111); // root
        write_proc(root.path(), 200, 100, 7, 222); // child, same session
        // A grandchild that created a NEW session is still owned.
        write_proc(root.path(), 250, 200, 99, 225);
        // Same session as the root but not a descendant: never counted.
        write_proc(root.path(), 300, 1, 7, 333);
        // Another tree whose parent is absent: excluded.
        write_proc(root.path(), 400, 999, 8, 444);
        let sample = ScopedMemorySample::read_in(
            root.path(),
            ProcessMemoryScope::OwnedTree {
                root_pid: 100,
                root_start_ticks: 111,
            },
        )
        .unwrap();
        assert!(sample.complete);
        assert_eq!(
            sample
                .members
                .iter()
                .map(|member| member.pid)
                .collect::<Vec<_>>(),
            vec![100, 200, 250]
        );
        assert_eq!(sample.members[2].start_ticks, 225);
        assert_eq!(sample.totals.rss_kib, Some(300));
        assert_eq!(sample.totals.pss_kib, Some(150));
        // The fixture exposes no Pss_Anon: the total stays unavailable.
        assert_eq!(sample.totals.pss_anon_kib, None);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn owned_tree_root_identity_failure_refuses_the_read() {
        let root = tempfile::tempdir().unwrap();
        write_proc(root.path(), 100, 1, 7, 111);
        // A recycled root PID fails closed: no session or empty-tree fallback.
        let mismatch = ScopedMemorySample::read_in(
            root.path(),
            ProcessMemoryScope::OwnedTree {
                root_pid: 100,
                root_start_ticks: 999,
            },
        );
        assert!(mismatch.is_err());
        // An absent root fails the same way.
        let absent = ScopedMemorySample::read_in(
            root.path(),
            ProcessMemoryScope::OwnedTree {
                root_pid: 424242,
                root_start_ticks: 1,
            },
        );
        assert!(absent.is_err());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn owned_tree_member_read_failure_stays_incomplete() {
        let root = tempfile::tempdir().unwrap();
        write_proc(root.path(), 100, 1, 7, 111);
        write_proc(root.path(), 200, 100, 7, 222);
        // The member's rollup vanished after membership was established (it
        // exited or the read failed): a member error, never a silently
        // narrowed tree with summed totals.
        std::fs::remove_file(root.path().join("200").join("smaps_rollup")).unwrap();
        let sample = ScopedMemorySample::read_in(
            root.path(),
            ProcessMemoryScope::OwnedTree {
                root_pid: 100,
                root_start_ticks: 111,
            },
        )
        .unwrap();
        assert!(!sample.complete);
        assert_eq!(sample.totals, ScopedMemoryTotals::default());
        assert!(sample.errors.iter().any(|error| error.pid == 200));
        assert_eq!(
            sample
                .members
                .iter()
                .map(|member| member.pid)
                .collect::<Vec<_>>(),
            vec![100]
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn validated_anchor_accepts_self_and_every_ancestor() {
        let root = tempfile::tempdir().unwrap();
        write_proc(root.path(), 1, 0, 7, 11);
        // The root is in a different session: membership is the PPID chain,
        // so the session is irrelevant to the anchor's admissibility.
        write_proc(root.path(), 100, 1, 99, 111);
        write_proc(root.path(), 200, 100, 7, 222);
        write_proc(root.path(), 500, 200, 7, 555); // caller
        for (pid, ticks) in [(500, 555), (200, 222), (100, 111)] {
            assert_eq!(
                ProcessMemoryScope::owned_tree_rooted_at_in(root.path(), 500, pid, ticks).unwrap(),
                ProcessMemoryScope::OwnedTree {
                    root_pid: pid,
                    root_start_ticks: ticks,
                },
                "pid {pid}"
            );
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn validated_anchor_refuses_a_live_process_that_does_not_own_the_caller() {
        let root = tempfile::tempdir().unwrap();
        write_proc(root.path(), 1, 0, 7, 11);
        write_proc(root.path(), 200, 1, 7, 222);
        write_proc(root.path(), 500, 200, 7, 555); // caller
        // A live, identity-matching process in a different tree. The
        // explicit-root read measures it happily — that is its job — so the
        // ancestry walk is the only thing between it and an unrelated subtree
        // published as this run's owned tree.
        write_proc(root.path(), 900, 1, 7, 999);
        let refused = ProcessMemoryScope::owned_tree_rooted_at_in(root.path(), 500, 900, 999);
        assert_eq!(
            refused.unwrap_err().kind(),
            io::ErrorKind::InvalidData,
            "a foreign anchor is refused, not silently sampled"
        );
        // Non-vacuity: the generic explicit-root API still measures that tree,
        // which is exactly why production custody must not hand it an
        // unvalidated anchor.
        let sample = ScopedMemorySample::read_in(
            root.path(),
            ProcessMemoryScope::OwnedTree {
                root_pid: 900,
                root_start_ticks: 999,
            },
        )
        .unwrap();
        assert!(sample.complete);
        assert_eq!(sample.members.len(), 1);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn validated_anchor_refuses_recycled_absent_and_sentinel_roots() {
        let root = tempfile::tempdir().unwrap();
        write_proc(root.path(), 1, 0, 7, 11);
        write_proc(root.path(), 100, 1, 7, 111);
        write_proc(root.path(), 500, 100, 7, 555); // caller
        // A recycled PID: the instance identity does not match.
        assert_eq!(
            ProcessMemoryScope::owned_tree_rooted_at_in(root.path(), 500, 100, 999)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        // An absent root.
        assert_eq!(
            ProcessMemoryScope::owned_tree_rooted_at_in(root.path(), 500, 424242, 1)
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound
        );
        // The scheduler is not a process.
        assert_eq!(
            ProcessMemoryScope::owned_tree_rooted_at_in(root.path(), 500, 0, 1)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn validated_anchor_refuses_a_broken_or_unreadable_chain() {
        let root = tempfile::tempdir().unwrap();
        write_proc(root.path(), 1, 0, 7, 11);
        write_proc(root.path(), 100, 1, 7, 111);
        // A self-parented caller cannot be walked.
        write_proc(root.path(), 600, 600, 7, 666);
        // A parentless caller whose chain never reaches the root.
        write_proc(root.path(), 700, 0, 7, 777);
        // An ancestor missing from the table ends the walk.
        write_proc(root.path(), 800, 999, 7, 888);
        for (caller, reason) in [
            (600, "self-parented caller"),
            (700, "parentless caller"),
            (800, "absent ancestor"),
            (424242, "absent caller"),
        ] {
            assert!(
                ProcessMemoryScope::owned_tree_rooted_at_in(root.path(), caller, 100, 111).is_err(),
                "{reason}"
            );
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn validated_anchor_bounds_the_ancestor_walk() {
        let root = tempfile::tempdir().unwrap();
        // A chain deeper than the bound. The root is genuinely an ancestor,
        // but the walk refuses once the bound is exceeded rather than
        // continuing indefinitely.
        let depth = ProcessMemoryScope::MAX_ANCESTOR_HOPS + 2;
        for step in 0..depth {
            let pid = 10_000 + step as u32;
            let ppid = if step == 0 { 1 } else { pid - 1 };
            write_proc(root.path(), pid, ppid, 7, u64::from(pid));
        }
        let caller = 10_000 + depth as u32 - 1;
        assert!(
            ProcessMemoryScope::owned_tree_rooted_at_in(root.path(), caller, 10_000, 10_000)
                .is_err(),
            "a chain beyond the bound is refused"
        );
        // Exactly at the bound still resolves, so the refusal above is the
        // bound and not a broken walk.
        let at_bound = caller - ProcessMemoryScope::MAX_ANCESTOR_HOPS as u32;
        assert_eq!(
            ProcessMemoryScope::owned_tree_rooted_at_in(
                root.path(),
                caller,
                at_bound,
                u64::from(at_bound),
            )
            .unwrap(),
            ProcessMemoryScope::OwnedTree {
                root_pid: at_bound,
                root_start_ticks: u64::from(at_bound),
            }
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn validated_anchor_scope_samples_exactly_the_anchored_tree() {
        let root = tempfile::tempdir().unwrap();
        write_proc(root.path(), 1, 0, 7, 11);
        write_proc(root.path(), 100, 1, 7, 111); // native parent
        write_proc(root.path(), 200, 100, 7, 222); // engine child
        write_proc(root.path(), 250, 200, 99, 225); // worker that called setsid
        write_proc(root.path(), 300, 1, 7, 333); // unrelated same-session process
        write_proc(root.path(), 500, 200, 7, 555); // caller: the engine itself
        let scope =
            ProcessMemoryScope::owned_tree_rooted_at_in(root.path(), 500, 100, 111).unwrap();
        let sample = ScopedMemorySample::read_in(root.path(), scope).unwrap();
        assert!(sample.complete);
        assert_eq!(
            sample
                .members
                .iter()
                .map(|member| member.pid)
                .collect::<Vec<_>>(),
            vec![100, 200, 250, 500]
        );
        assert_eq!(sample.totals.rss_kib, Some(400));
        assert_eq!(sample.totals.pss_kib, Some(200));
    }

    #[test]
    fn scope_labels_distinguish_session_from_owned_tree() {
        assert_eq!(ProcessMemoryScope::Session(7).to_string(), "session 7");
        assert_eq!(
            ProcessMemoryScope::OwnedTree {
                root_pid: 100,
                root_start_ticks: 111,
            }
            .to_string(),
            "owned tree rooted at pid 100 (start 111)"
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn current_tree_sample_includes_this_process() {
        let scope = ProcessMemoryScope::for_current_tree().unwrap();
        let sample = ScopedMemorySample::read(scope).unwrap();
        assert!(
            sample
                .members
                .iter()
                .any(|member| member.pid == std::process::id())
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn scoped_sample_wire_roundtrip_preserves_availability() {
        // The diagnostic contract decodes parent-side: a serialized sample
        // must round-trip with member identity and unavailable fields intact.
        let sample = ScopedMemorySample::aggregate(
            ProcessMemoryScope::Session(7),
            vec![member(100, Some(800), Some(500), None)],
            Vec::new(),
            0,
        );
        let bytes = serde_json::to_vec(&sample).unwrap();
        let decoded: ScopedMemorySample = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, sample);
        assert_eq!(decoded.totals.pss_file_kib, None);
        // An incomplete sample round-trips with every total still absent.
        let incomplete = ScopedMemorySample::aggregate(
            ProcessMemoryScope::Session(7),
            vec![member(100, Some(800), Some(500), None)],
            vec![ScopedMemoryError {
                pid: 9,
                error: "boom".to_owned(),
            }],
            0,
        );
        let bytes = serde_json::to_vec(&incomplete).unwrap();
        let decoded: ScopedMemorySample = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, incomplete);
        assert!(!decoded.complete);
        assert_eq!(decoded.totals, ScopedMemoryTotals::default());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn scoped_wire_decode_rejects_unknown_fields() {
        // Strict nested DTOs: an unknown key fails at every level rather than
        // being silently dropped by the decoder.
        let sample = ScopedMemorySample::aggregate(
            ProcessMemoryScope::Session(7),
            vec![member(100, Some(800), Some(500), None)],
            vec![ScopedMemoryError {
                pid: 9,
                error: "boom".to_owned(),
            }],
            0,
        );
        let good = serde_json::to_vec(&sample).unwrap();
        let well_formed: ScopedMemorySample = serde_json::from_slice(&good).unwrap();
        assert_eq!(well_formed, sample);

        let value: serde_json::Value = serde_json::from_slice(&good).unwrap();
        let mut top = value.clone();
        top.as_object_mut()
            .unwrap()
            .insert("bogus".to_owned(), 0.into());
        assert!(serde_json::from_value::<ScopedMemorySample>(top).is_err());
        let mut totals = value.clone();
        totals["totals"]["bogus"] = 0.into();
        assert!(serde_json::from_value::<ScopedMemorySample>(totals).is_err());
        let mut member = value.clone();
        member["members"][0]["bogus"] = 0.into();
        assert!(serde_json::from_value::<ScopedMemorySample>(member).is_err());
        let mut memory = value.clone();
        memory["members"][0]["memory"]["bogus"] = 0.into();
        assert!(serde_json::from_value::<ScopedMemorySample>(memory).is_err());
        let mut error = value.clone();
        error["errors"][0]["bogus"] = 0.into();
        assert!(serde_json::from_value::<ScopedMemorySample>(error).is_err());

        // The externally tagged scope variant payload is strict the same way.
        let scope: ProcessMemoryScope = serde_json::from_value(serde_json::json!({
            "owned_tree": {"root_pid": 100, "root_start_ticks": 111}
        }))
        .unwrap();
        assert_eq!(
            scope,
            ProcessMemoryScope::OwnedTree {
                root_pid: 100,
                root_start_ticks: 111,
            }
        );
        assert!(
            serde_json::from_value::<ProcessMemoryScope>(serde_json::json!({
                "owned_tree": {"root_pid": 100, "root_start_ticks": 111, "bogus": 0}
            }))
            .is_err()
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn current_session_sample_includes_this_process() {
        let scope = ProcessMemoryScope::for_current_session().unwrap();
        let sample = ScopedMemorySample::read(scope).unwrap();
        assert!(
            sample
                .members
                .iter()
                .any(|member| member.pid == std::process::id())
        );
        if sample.complete {
            assert!(sample.totals.pss_kib.is_some());
        }
    }
}
