// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process resource-limit helpers for native benchmark execution.

/// Raise the process open-file soft limit to its inherited hard limit.
///
/// A benchmark with many concurrent HTTP/1 requests needs one socket per
/// in-flight request. Raising only to the inherited hard limit needs no extra
/// privilege and leaves externally imposed limits intact. On Linux, also reserve
/// descriptor-table capacity before runtime threads start: any descriptor
/// allocation (socket, timerfd, eventfd or file) that grows a shared table waits
/// for an RCU grace period. No connections are opened.
///
/// A returned reservation error is non-fatal and must be reported only after
/// logging is initialized; an outer error means raising the limit failed.
#[cfg(unix)]
pub fn raise_fd_limit() -> std::io::Result<Option<std::io::Error>> {
    raise_fd_limit_with(
        |limit| {
            // SAFETY: `limit` is a valid mutable pointer to initialized storage.
            if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, limit) } == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        },
        |limit| {
            // SAFETY: `limit` is a valid pointer to the `rlimit` read above.
            if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, limit) } == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        },
        || {
            #[cfg(target_os = "linux")]
            {
                reserve_fd_table()
            }
            #[cfg(not(target_os = "linux"))]
            {
                Ok(())
            }
        },
    )
}

/// Reserve Linux's process-wide descriptor table without retaining descriptors.
///
/// The bounded target costs roughly 8.3 MiB of kernel memory at one million
/// slots on 64-bit systems, charged per process to its memory cgroup. It is not
/// a strict size ceiling: a free slot may be above the target, existing larger
/// tables are not shrunk, and later allocations retain normal expansion.
#[cfg(target_os = "linux")]
fn reserve_fd_table() -> std::io::Result<()> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` points to initialized writable storage.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let capacity = limit.rlim_cur.min(1 << 20);
    // Linux's initial table already covers descriptors 0..64. This also avoids
    // spending scarce descriptors when a process inherits a very small limit.
    if capacity <= 64 {
        return Ok(());
    }
    // SAFETY: eventfd takes scalar arguments and returns a fresh owned fd.
    let source = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
    if source < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `source` is the successful fresh descriptor returned above.
    let source = unsafe { OwnedFd::from_raw_fd(source) };
    // F_DUPFD_CLOEXEC finds a free slot; unlike dup2 it cannot replace an
    // inherited descriptor. The minimum is inside the unchanged soft limit.
    // SAFETY: `source` stays alive and the bounded minimum fits in an int.
    let high = unsafe {
        libc::fcntl(
            source.as_raw_fd(),
            libc::F_DUPFD_CLOEXEC,
            (capacity - 1) as libc::c_int,
        )
    };
    if high < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: fcntl returned a new descriptor distinct from `source`.
    // Closing both retains the expanded table but no socket or eventfd state.
    drop(unsafe { OwnedFd::from_raw_fd(high) });
    Ok(())
}

/// No-op where POSIX resource limits are unavailable.
#[cfg(not(unix))]
pub fn raise_fd_limit() -> std::io::Result<Option<std::io::Error>> {
    Ok(None)
}

/// Lower the process data-segment soft limit (`RLIMIT_DATA`) to `bytes`,
/// never raising an inherited lower limit. Since Linux 4.7 the limit counts
/// writable private mappings, not `PROT_NONE` reservations such as thread
/// stack guards or unused malloc arena reserves. Allocation beyond the cap
/// fails, which aborts this process instead of exhausting its host or pod.
#[cfg(all(unix, any(test, feature = "kube")))]
pub fn cap_data_segment(bytes: u64) -> std::io::Result<()> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid mutable pointer to initialized storage.
    if unsafe { libc::getrlimit(libc::RLIMIT_DATA, &mut limit) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let requested = bytes as libc::rlim_t;
    if limit.rlim_cur != libc::RLIM_INFINITY && limit.rlim_cur <= requested {
        return Ok(());
    }
    limit.rlim_cur = if limit.rlim_max == libc::RLIM_INFINITY {
        requested
    } else {
        requested.min(limit.rlim_max)
    };
    // SAFETY: `limit` is a valid pointer to the `rlimit` read above.
    if unsafe { libc::setrlimit(libc::RLIMIT_DATA, &limit) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// No-op where POSIX resource limits are unavailable.
#[cfg(all(not(unix), any(test, feature = "kube")))]
pub fn cap_data_segment(_bytes: u64) -> std::io::Result<()> {
    Ok(())
}

#[cfg(unix)]
fn raise_fd_limit_with(
    get_limit: impl FnOnce(&mut libc::rlimit) -> std::io::Result<()>,
    set_limit: impl FnOnce(&libc::rlimit) -> std::io::Result<()>,
    reserve: impl FnOnce() -> std::io::Result<()>,
) -> std::io::Result<Option<std::io::Error>> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    get_limit(&mut limit)?;
    if limit.rlim_cur < limit.rlim_max {
        limit.rlim_cur = limit.rlim_max;
        set_limit(&limit)?;
    }
    // Capacity is an optimization, not a prerequisite for a valid run. Return
    // its error without logging before the caller has initialized its subscriber.
    Ok(reserve().err())
}

#[cfg(all(unix, test))]
mod tests {
    use std::io;

    /// Runs `check` in a forked child (so the limit never touches the test
    /// process) and returns the child's exit status code.
    fn in_forked_child(check: impl FnOnce() -> i32) -> i32 {
        // SAFETY: these checks use syscalls and stack-only parsing after fork,
        // never logging, allocation, panicking or user-space synchronization.
        let child = unsafe { libc::fork() };
        if child == 0 {
            // SAFETY: `_exit` terminates the child without running destructors.
            unsafe { libc::_exit(check()) }
        }
        if child < 0 {
            return -1;
        }
        let mut status = 0;
        loop {
            // SAFETY: `child` identifies our child and `status` is writable.
            if unsafe { libc::waitpid(child, &mut status, 0) } >= 0 {
                return if libc::WIFEXITED(status) {
                    libc::WEXITSTATUS(status)
                } else {
                    -1
                };
            }
            if io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                return -1;
            }
        }
    }

    /// Reads the data-segment soft limit without panicking, so it is safe in
    /// a forked child.
    fn current_data_segment_limit() -> Option<libc::rlim_t> {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `limit` is a valid mutable pointer to initialized storage.
        (unsafe { libc::getrlimit(libc::RLIMIT_DATA, &mut limit) } == 0).then_some(limit.rlim_cur)
    }

    #[test]
    fn data_segment_cap_lowers_but_never_raises_the_limit() {
        let code = in_forked_child(|| {
            i32::from(
                !(super::cap_data_segment(64 << 30).is_ok()
                    && current_data_segment_limit() == Some(64 << 30)
                    && super::cap_data_segment(128 << 30).is_ok()
                    && current_data_segment_limit() == Some(64 << 30)
                    && super::cap_data_segment(32 << 30).is_ok()
                    && current_data_segment_limit() == Some(32 << 30)),
            )
        });
        assert_eq!(code, 0);
    }

    #[cfg(target_os = "linux")]
    fn current_data_bytes() -> Option<u64> {
        // Read VmData inside the forked child with stack-only storage so the
        // baseline cannot race another harness thread between a parent read
        // and fork. SAFETY: the path is NUL-terminated and opens a new fd.
        let fd = unsafe {
            libc::open(
                c"/proc/self/status".as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return None;
        }
        let mut buffer = [0_u8; 8192];
        // SAFETY: `buffer` is writable for its entire length and fd is live.
        let count = unsafe { libc::read(fd, buffer.as_mut_ptr().cast(), buffer.len()) };
        // SAFETY: this helper owns `fd` and closes it on every path.
        unsafe { libc::close(fd) };
        let text = std::str::from_utf8(buffer.get(..usize::try_from(count).ok()?)?).ok()?;
        text.lines().find_map(|line| {
            line.strip_prefix("VmData:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        })
    }

    #[cfg(target_os = "linux")]
    fn anonymous_mapping(size: usize, protection: libc::c_int) -> *mut libc::c_void {
        // SAFETY: this requests a new anonymous mapping with no file descriptor;
        // the caller checks MAP_FAILED and unmaps every successful result.
        unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                protection,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn data_segment_cap_refuses_writable_growth_beyond_current_headroom() {
        let code = in_forked_child(|| {
            // An absolute cap below the child's existing mappings would make
            // the negative control vacuous, so measure at the point of use.
            let Some(cap) =
                current_data_bytes().and_then(|used| used.checked_add(64 * 1024 * 1024))
            else {
                return 1;
            };
            // The same writable size must work before the cap, proving the
            // later ENOMEM is attributable to RLIMIT_DATA, not host overcommit.
            let uncapped = anonymous_mapping(128 * 1024 * 1024, libc::PROT_READ | libc::PROT_WRITE);
            if uncapped == libc::MAP_FAILED {
                return -1;
            }
            // SAFETY: `uncapped` is the live 128 MiB mapping returned above.
            if unsafe { libc::munmap(uncapped, 128 * 1024 * 1024) } != 0 {
                return -2;
            }
            if super::cap_data_segment(cap).is_err() {
                return 2;
            }
            let small = anonymous_mapping(16 * 1024 * 1024, libc::PROT_READ | libc::PROT_WRITE);
            if small == libc::MAP_FAILED {
                return 3;
            }
            // SAFETY: `small` is the live 16 MiB mapping returned above.
            if unsafe { libc::munmap(small, 16 * 1024 * 1024) } != 0 {
                return 4;
            }
            // PROT_NONE reservations do not count against Linux RLIMIT_DATA.
            let inaccessible = anonymous_mapping(128 * 1024 * 1024, libc::PROT_NONE);
            if inaccessible == libc::MAP_FAILED {
                return 5;
            }
            // SAFETY: `inaccessible` is the live 128 MiB mapping returned above.
            if unsafe { libc::munmap(inaccessible, 128 * 1024 * 1024) } != 0 {
                return 6;
            }
            let large = anonymous_mapping(128 * 1024 * 1024, libc::PROT_READ | libc::PROT_WRITE);
            if large != libc::MAP_FAILED {
                // SAFETY: the unexpected mapping is live and must not leak.
                unsafe { libc::munmap(large, 128 * 1024 * 1024) };
                return 7;
            }
            i32::from(io::Error::last_os_error().raw_os_error() != Some(libc::ENOMEM))
        });
        assert_eq!(code, 0);
    }

    /// Read kernel table capacity using only async-signal-safe syscalls and
    /// stack storage, so this also works after fork in the multithreaded harness.
    #[cfg(target_os = "linux")]
    fn fd_table_capacity() -> Option<usize> {
        // SAFETY: the path is NUL-terminated and open returns a new fd.
        let fd = unsafe {
            libc::open(
                c"/proc/self/status".as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return None;
        }
        let mut buffer = [0_u8; 8192];
        // SAFETY: `buffer` is writable for its entire length and fd is live.
        let count = unsafe { libc::read(fd, buffer.as_mut_ptr().cast(), buffer.len()) };
        // SAFETY: this helper owns `fd` and closes it once, including read failure.
        unsafe { libc::close(fd) };
        let text = std::str::from_utf8(buffer.get(..usize::try_from(count).ok()?)?).ok()?;
        text.lines()
            .find_map(|line| line.strip_prefix("FDSize:")?.trim().parse().ok())
    }

    #[cfg(target_os = "linux")]
    fn open_fd_count(limit: libc::rlim_t) -> usize {
        (0..limit as libc::c_int)
            // SAFETY: F_GETFD only queries the numeric fd, taking no pointer.
            .filter(|fd| unsafe { libc::fcntl(*fd, libc::F_GETFD) } >= 0)
            .count()
    }

    /// Isolate a cold table from inherited runner descriptors. Closing alone
    /// does not shrink an existing table; the second fork copies only the slots
    /// through the highest remaining open descriptor (at most stderr).
    #[cfg(target_os = "linux")]
    fn in_cold_fd_table_child(check: impl FnOnce() -> i32) -> i32 {
        in_forked_child(|| {
            // Earlier subprocess tests install wait-timeout's process-global
            // SIGCHLD handler. It writes to an inherited self-pipe and aborts on
            // EBADF after close_range, when our second child exits. Block it
            // before closing descriptors, only in this disposable child. Direct
            // waitpid still works with SIGCHLD blocked (unlike SIG_IGN).
            let mut blocked = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
            // SAFETY: all three calls use valid stack storage; sigemptyset
            // initializes it before use. These calls are async-signal-safe.
            if unsafe {
                libc::sigemptyset(blocked.as_mut_ptr()) != 0
                    || libc::sigaddset(blocked.as_mut_ptr(), libc::SIGCHLD) != 0
                    || libc::sigprocmask(libc::SIG_BLOCK, blocked.as_ptr(), std::ptr::null_mut())
                        != 0
            } {
                return 80;
            }
            // SAFETY: the first child has its own descriptor table; closing
            // inherited non-stdio descriptors cannot affect the test runner.
            if unsafe { libc::syscall(libc::SYS_close_range, 3_u32, u32::MAX, 0_u32) } != 0 {
                // Older kernels may lack close_range. The bounded fallback
                // covers Linux's default maximum; the cold-table check below
                // explicitly skips if larger inherited descriptors remain.
                for fd in 3..(1 << 20) {
                    // SAFETY: close takes a numeric descriptor and no pointers.
                    unsafe { libc::close(fd) };
                }
            }
            in_forked_child(check)
        })
    }

    /// Pin the startup prerequisite, not noisy wall-clock latency: all request
    /// sockets and deadline timerfds inside this limit fit without table growth.
    /// A raise-only startup helper fails this test.
    #[cfg(target_os = "linux")]
    #[test]
    fn startup_reserves_fd_table_without_leaks_or_limit_changes() {
        use std::process::{Command, Stdio};
        use std::time::Duration;
        use wait_timeout::ChildExt;

        // Reproduce the full-suite prerequisite even when selected alone:
        // wait-timeout permanently registers a SIGCHLD self-pipe handler.
        let mut child = Command::new(std::env::current_exe().expect("test executable"))
            .arg("--list")
            .stdout(Stdio::null())
            .spawn()
            .expect("spawn handler initialization child");
        let status = child.wait_timeout(Duration::from_secs(15));
        if !matches!(status, Ok(Some(_))) {
            let _ = child.kill();
            let _ = child.wait();
        }
        assert!(
            status
                .expect("initialize SIGCHLD handler")
                .expect("child completed")
                .success()
        );

        let code = in_cold_fd_table_child(|| {
            let mut inherited = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: inherited is writable initialized rlimit storage.
            if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut inherited) } != 0 {
                return 1;
            }
            let bound = inherited.rlim_max.min(4096);
            if bound <= 64 {
                return 78;
            }
            let limit = libc::rlimit {
                rlim_cur: bound,
                rlim_max: bound,
            };
            // SAFETY: limit is initialized; only this child lowers its limits.
            if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) } != 0 {
                return 1;
            }
            match fd_table_capacity() {
                None => return 77,
                Some(capacity) if capacity >= bound as usize => return 79,
                Some(_) => {}
            }
            let count = open_fd_count(bound);
            if super::raise_fd_limit().is_err() {
                return 1;
            }
            let is_reserved =
                fd_table_capacity().is_some_and(|capacity| capacity >= bound as usize);
            let has_no_leak = open_fd_count(bound) == count;
            let mut after = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: after is writable initialized rlimit storage.
            let has_same_limit = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut after) } == 0
                && after.rlim_cur == bound
                && after.rlim_max == bound;
            i32::from(!(is_reserved && has_no_leak && has_same_limit))
        });
        match code {
            77 => eprintln!("SKIP: fd-table regression requires readable procfs FDSize"),
            78 => eprintln!("SKIP: fd-table regression requires an inherited hard limit above 64"),
            79 => eprintln!("SKIP: runner descriptors could not be isolated into a cold fd table"),
            _ => assert_eq!(
                code, 0,
                "startup must reserve FD capacity without retaining FDs or changing limits"
            ),
        }
    }

    #[test]
    fn uses_hard_limit_for_open_file_soft_limit() {
        super::raise_fd_limit_with(
            |limit| {
                *limit = libc::rlimit {
                    rlim_cur: 1_024,
                    rlim_max: 524_288,
                };
                Ok(())
            },
            |limit| {
                assert_eq!(limit.rlim_cur, limit.rlim_max);
                Ok(())
            },
            || Ok(()),
        )
        .expect("raise FD limit");
    }

    #[test]
    fn propagates_getrlimit_failure() {
        let result = super::raise_fd_limit_with(
            |_| Err(io::Error::from_raw_os_error(libc::EPERM)),
            |_| panic!("setrlimit must not run after getrlimit fails"),
            || panic!("reservation must not run after getrlimit fails"),
        );
        assert_eq!(result.unwrap_err().raw_os_error(), Some(libc::EPERM));
    }

    #[test]
    fn propagates_setrlimit_failure() {
        let result = super::raise_fd_limit_with(
            |limit| {
                *limit = libc::rlimit {
                    rlim_cur: 1_024,
                    rlim_max: 524_288,
                };
                Ok(())
            },
            |_| Err(io::Error::from_raw_os_error(libc::EPERM)),
            || panic!("reservation must not run after setrlimit fails"),
        );
        assert_eq!(result.unwrap_err().raw_os_error(), Some(libc::EPERM));
    }

    #[test]
    fn returns_reservation_failure_without_failing_limit_setup() {
        let result = super::raise_fd_limit_with(
            |limit| {
                *limit = libc::rlimit {
                    rlim_cur: 1_024,
                    rlim_max: 4_096,
                };
                Ok(())
            },
            |limit| {
                assert_eq!(limit.rlim_cur, 4_096);
                Ok(())
            },
            || Err(io::Error::from_raw_os_error(libc::EPERM)),
        );
        assert_eq!(
            result
                .expect("limit setup succeeds")
                .map(|error| error.raw_os_error()),
            Some(Some(libc::EPERM))
        );
    }
}
