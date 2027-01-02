// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Memory this process can still use before an observable limit.
//!
//! The headroom is the smallest of the host's `MemAvailable` and, for every
//! memory cgroup level visible from this process, its limit minus its working
//! set. Both cgroup hierarchies are read at their conventional mount points
//! (`/sys/fs/cgroup` and `/sys/fs/cgroup/memory`): the v2 unified hierarchy
//! (`memory.max`, `memory.current`, `inactive_file` in `memory.stat`) and the
//! v1 memory controller (`memory.limit_in_bytes`, `memory.usage_in_bytes`,
//! `total_inactive_file`). The working set excludes inactive file pages, as
//! the kernel reclaims them before it reports an out-of-memory condition; a
//! recently read dataset file therefore does not shrink the headroom.
//!
//! This is an estimate, not a reservation. It does not read `mountinfo`, so
//! a hierarchy mounted elsewhere goes unseen; a cgroup namespace hides the
//! levels above its root; `memory.high` throttling and reclaimable active file
//! pages are not modelled; and other processes keep allocating after the read.
//!
//! An unlimited level (`max`, or the v1 near-`i64::MAX` sentinel) imposes
//! nothing, so the host value bounds it. A level whose usage already exceeds
//! its limit reports zero rather than wrapping. A missing, unreadable or
//! malformed file contributes nothing, so a host where nothing can be read
//! (non-Linux, or a sandbox without `/proc`) reports `None`, which callers
//! must treat as "unknown", never as "no memory".
//!
//! `/proc` and cgroup files report a zero length, so these are deliberately not
//! size-checked artifact reads: each parse is bounded by the kernel's own short
//! text.

use std::path::{Path, PathBuf};

use super::host_memory::meminfo_field_bytes;

/// The headroom for this process on this host, or `None` when nothing can be
/// read.
#[must_use]
pub fn memory_headroom_bytes() -> Option<u64> {
    memory_headroom_under(Path::new("/"))
}

/// The headroom with every probed path resolved below `root`.
///
/// `root` is `/` in production; tests pass a directory laid out like a host
/// (`proc/self/cgroup`, `proc/meminfo`, `sys/fs/cgroup/...`).
fn memory_headroom_under(root: &Path) -> Option<u64> {
    let host = std::fs::read_to_string(root.join("proc/meminfo"))
        .ok()
        .and_then(|text| meminfo_field_bytes(&text, "MemAvailable"));
    let membership = std::fs::read_to_string(root.join("proc/self/cgroup")).unwrap_or_default();
    let cgroup = cgroup_headroom(root, &membership);
    match (host, cgroup) {
        (Some(host), Some(cgroup)) => Some(host.min(cgroup)),
        (host, cgroup) => host.or(cgroup),
    }
}

/// The smallest limit-minus-working-set over every visible cgroup level.
fn cgroup_headroom(root: &Path, membership: &str) -> Option<u64> {
    let mut smallest: Option<u64> = None;
    for line in membership.lines() {
        // `hierarchy-id:controllers:path`; the path may itself contain ':'.
        let mut fields = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let level = if id == "0" && controllers.is_empty() {
            levels_headroom(&root.join("sys/fs/cgroup"), path, &V2)
        } else if controllers
            .split(',')
            .any(|controller| controller == "memory")
        {
            levels_headroom(&root.join("sys/fs/cgroup/memory"), path, &V1)
        } else {
            continue;
        };
        if let Some(level) = level {
            smallest = Some(smallest.map_or(level, |smallest| smallest.min(level)));
        }
    }
    smallest
}

/// File names of one cgroup hierarchy's memory accounting.
struct Hierarchy {
    limit: &'static str,
    usage: &'static str,
    inactive_file: &'static str,
}

const V2: Hierarchy = Hierarchy {
    limit: "memory.max",
    usage: "memory.current",
    inactive_file: "inactive_file",
};

const V1: Hierarchy = Hierarchy {
    limit: "memory.limit_in_bytes",
    usage: "memory.usage_in_bytes",
    inactive_file: "total_inactive_file",
};

/// The smallest headroom from this process's cgroup up to the mount root.
///
/// A container with its own cgroup namespace sees its cgroup as `/`, so its
/// limit is the mount root's own file. Without a namespace the host path may
/// not be mounted inside the container; the walk then still reads the levels
/// that exist, including the mount root. A path that leaves the namespace
/// (`/../..`, reported for a process outside the reader's cgroup namespace)
/// names no directory under the mount, so only the mount root is read.
fn levels_headroom(mount: &Path, cgroup_path: &str, hierarchy: &Hierarchy) -> Option<u64> {
    let relative = cgroup_path.trim_start_matches('/');
    let leaves_mount = Path::new(relative)
        .components()
        .any(|component| !matches!(component, std::path::Component::Normal(_)));
    let mut directory: PathBuf = if leaves_mount {
        mount.to_path_buf()
    } else {
        mount.join(relative)
    };
    let mut smallest: Option<u64> = None;
    loop {
        if let Some(level) = level_headroom(&directory, hierarchy) {
            smallest = Some(smallest.map_or(level, |smallest| smallest.min(level)));
        }
        if directory == mount || !directory.pop() || !directory.starts_with(mount) {
            break;
        }
    }
    smallest
}

/// One level's limit minus working set, or `None` when the level imposes no
/// limit or cannot be read.
fn level_headroom(directory: &Path, hierarchy: &Hierarchy) -> Option<u64> {
    let limit = read_trimmed(&directory.join(hierarchy.limit))?;
    let limit = parse_limit(&limit)?;
    let usage: u64 = read_trimmed(&directory.join(hierarchy.usage))?
        .parse()
        .ok()?;
    let inactive_file = std::fs::read_to_string(directory.join("memory.stat"))
        .ok()
        .and_then(|stat| stat_field(&stat, hierarchy.inactive_file))
        .unwrap_or(0);
    let working_set = usage.saturating_sub(inactive_file);
    Some(limit.saturating_sub(working_set))
}

/// A limit in bytes, or `None` for an unlimited level.
///
/// v2 writes `max`; v1 writes `PAGE_COUNTER_MAX` pages rounded down, which is
/// just under `i64::MAX` on every page size, so anything at or above
/// `i64::MAX / 2` is treated as unlimited rather than as a real limit.
fn parse_limit(text: &str) -> Option<u64> {
    if text == "max" {
        return None;
    }
    let limit: u64 = text.parse().ok()?;
    (limit < (i64::MAX as u64) / 2).then_some(limit)
}

fn stat_field(stat: &str, field: &str) -> Option<u64> {
    stat.lines().find_map(|line| {
        let (name, value) = line.split_once(' ')?;
        (name == field).then(|| value.trim().parse().ok())?
    })
}

fn read_trimmed(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|text| text.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    struct Host(tempfile::TempDir);

    impl Host {
        fn new() -> Self {
            Self(tempfile::tempdir().expect("temporary host root"))
        }

        fn write(&self, relative: &str, text: &str) -> &Self {
            let path = self.0.path().join(relative);
            std::fs::create_dir_all(path.parent().expect("a parent")).expect("directories");
            std::fs::write(path, text).expect("file");
            self
        }

        fn meminfo(&self, available: u64) -> &Self {
            self.write(
                "proc/meminfo",
                &format!(
                    "MemTotal: {} kB\nMemAvailable: {} kB\n",
                    64 * GIB / 1024,
                    available / 1024
                ),
            )
        }

        fn headroom(&self) -> Option<u64> {
            memory_headroom_under(self.0.path())
        }
    }

    #[test]
    fn nothing_readable_is_unknown_not_zero() {
        assert_eq!(Host::new().headroom(), None);
    }

    #[test]
    fn host_available_memory_bounds_a_process_outside_any_limit() {
        let host = Host::new();
        host.meminfo(10 * GIB).write("proc/self/cgroup", "0::/\n");
        assert_eq!(host.headroom(), Some(10 * GIB));
    }

    #[test]
    fn v2_limit_minus_working_set_is_the_headroom() {
        let host = Host::new();
        host.meminfo(60 * GIB)
            .write("proc/self/cgroup", "0::/\n")
            .write("sys/fs/cgroup/memory.max", &format!("{}\n", 8 * GIB))
            .write("sys/fs/cgroup/memory.current", &format!("{}\n", 3 * GIB))
            .write(
                "sys/fs/cgroup/memory.stat",
                &format!("anon 1\ninactive_file {}\nactive_file 5\n", GIB),
            );
        // 8 GiB limit, 3 GiB usage of which 1 GiB is reclaimable file cache.
        assert_eq!(host.headroom(), Some(6 * GIB));
    }

    #[test]
    fn v2_unlimited_level_defers_to_the_host_and_ancestors() {
        let host = Host::new();
        host.meminfo(60 * GIB)
            .write("proc/self/cgroup", "0::/kubepods/pod/container\n")
            .write("sys/fs/cgroup/kubepods/pod/container/memory.max", "max\n")
            .write("sys/fs/cgroup/kubepods/pod/container/memory.current", "5\n")
            .write(
                "sys/fs/cgroup/kubepods/pod/memory.max",
                &format!("{}\n", 4 * GIB),
            )
            .write(
                "sys/fs/cgroup/kubepods/pod/memory.current",
                &format!("{GIB}\n"),
            );
        assert_eq!(
            host.headroom(),
            Some(3 * GIB),
            "the pod's limit bounds an unlimited container"
        );

        let unlimited = Host::new();
        unlimited
            .meminfo(12 * GIB)
            .write("proc/self/cgroup", "0::/\n")
            .write("sys/fs/cgroup/memory.max", "max\n")
            .write("sys/fs/cgroup/memory.current", "5\n");
        assert_eq!(unlimited.headroom(), Some(12 * GIB));
    }

    #[test]
    fn usage_past_the_limit_is_zero_headroom_not_an_underflow() {
        let host = Host::new();
        host.meminfo(60 * GIB)
            .write("proc/self/cgroup", "0::/\n")
            .write("sys/fs/cgroup/memory.max", &format!("{GIB}\n"))
            .write("sys/fs/cgroup/memory.current", &format!("{}\n", 2 * GIB));
        assert_eq!(host.headroom(), Some(0));
    }

    #[test]
    fn v1_memory_controller_is_read_and_its_unlimited_sentinel_ignored() {
        let host = Host::new();
        host.meminfo(60 * GIB)
            .write(
                "proc/self/cgroup",
                "12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n1:name=systemd:/x\n",
            )
            .write(
                "sys/fs/cgroup/memory/docker/abc/memory.limit_in_bytes",
                &format!("{}\n", 2 * GIB),
            )
            .write(
                "sys/fs/cgroup/memory/docker/abc/memory.usage_in_bytes",
                &format!("{GIB}\n"),
            )
            .write(
                "sys/fs/cgroup/memory/docker/abc/memory.stat",
                &format!("cache 9\ntotal_inactive_file {}\n", GIB / 2),
            )
            .write(
                "sys/fs/cgroup/memory/memory.limit_in_bytes",
                "9223372036854771712\n",
            )
            .write("sys/fs/cgroup/memory/memory.usage_in_bytes", "7\n");
        assert_eq!(host.headroom(), Some(GIB + GIB / 2));
    }

    #[test]
    fn malformed_and_missing_files_contribute_nothing() {
        let host = Host::new();
        host.meminfo(5 * GIB)
            .write("proc/self/cgroup", "garbage\n0::/a\n")
            .write("sys/fs/cgroup/a/memory.max", "not a number\n")
            .write("sys/fs/cgroup/a/memory.current", "1\n")
            .write("sys/fs/cgroup/memory.max", &format!("{}\n", 3 * GIB));
        // The root level has a limit but no usage file: unreadable, skipped.
        assert_eq!(host.headroom(), Some(5 * GIB));
    }

    #[test]
    fn a_cgroup_limit_alone_is_reported_without_meminfo() {
        let host = Host::new();
        host.write("proc/self/cgroup", "0::/\n")
            .write("sys/fs/cgroup/memory.max", &format!("{}\n", 2 * GIB))
            .write("sys/fs/cgroup/memory.current", &format!("{GIB}\n"));
        assert_eq!(host.headroom(), Some(GIB));
    }

    #[test]
    fn a_path_outside_the_namespace_reads_only_the_mount_root() {
        let host = Host::new();
        host.meminfo(60 * GIB)
            .write("proc/self/cgroup", "0::/../../escape\n")
            .write("sys/fs/cgroup/memory.max", &format!("{}\n", 4 * GIB))
            .write("sys/fs/cgroup/memory.current", &format!("{GIB}\n"))
            // A sibling of the mount the `..` path would otherwise reach.
            .write("sys/fs/escape/memory.max", "1\n")
            .write("sys/fs/escape/memory.current", "0\n")
            .write("sys/escape/memory.max", "1\n")
            .write("sys/escape/memory.current", "0\n");
        assert_eq!(host.headroom(), Some(3 * GIB));
    }

    #[test]
    fn parse_limit_distinguishes_unlimited_from_large_limits() {
        assert_eq!(parse_limit("max"), None);
        assert_eq!(parse_limit("9223372036854771712"), None);
        assert_eq!(parse_limit("68719476736"), Some(64 * GIB));
        assert_eq!(parse_limit("-1"), None);
        assert_eq!(parse_limit(""), None);
    }
}
