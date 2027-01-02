// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;

use super::set_parent_death_signal;

const ISOLATED_ENV: &str = "AIPERF_FSIO_PROCESS_ISOLATED_TEST";
const ROLE_ENV: &str = "AIPERF_FSIO_PROCESS_TEST_ROLE";
const LEGACY_ENV: &str = "AIPERF_FSIO_PROCESS_TEST_LEGACY";
const EXPECT_PID1_ENV: &str = "AIPERF_FSIO_PROCESS_TEST_EXPECT_PID1";
const GATE_FD_ENV: &str = "AIPERF_FSIO_PROCESS_TEST_GATE_FD";
const ISOLATED_TIMEOUT: Duration = Duration::from_secs(60);
const ISOLATED_KILL_GRACE: Duration = Duration::from_secs(10);
const READY_FD_ENV: &str = "AIPERF_FSIO_PROCESS_TEST_READY_FD";
const READY_FD: i32 = 42;
const CHILD_MARKER: &str = "AIPERF_FSIO_GUARD_CHILD=";
const TIMEOUT_MS: i32 = 10_000;

struct AllocationCounter;

#[global_allocator]
static ALLOCATOR: AllocationCounter = AllocationCounter;
static COUNT_ALLOCATIONS: AtomicBool = AtomicBool::new(false);
static ALLOCATION_COUNT: AtomicUsize = AtomicUsize::new(0);
static FORCE_RAW_WRITE_ZERO: AtomicBool = AtomicBool::new(false);

// The allocator is inert except inside the isolated forced-error test. Counting
// makes an allocating pre-exec error constructor fail that test without making
// allocation failure itself a prerequisite for the assertion.
unsafe impl GlobalAlloc for AllocationCounter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forward the unchanged layout to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forward the unchanged pointer and layout to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forward the unchanged layout to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forward the unchanged pointer, layout, and size to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn begin_allocation_check() {
    ALLOCATION_COUNT.store(0, Ordering::Relaxed);
    COUNT_ALLOCATIONS.store(true, Ordering::Relaxed);
}

fn finish_allocation_check() -> usize {
    COUNT_ALLOCATIONS.store(false, Ordering::Relaxed);
    ALLOCATION_COUNT.load(Ordering::Relaxed)
}

struct Subreaper(i32);

impl Subreaper {
    fn install() -> Self {
        let mut previous = 0_i32;
        // SAFETY: PR_GET_CHILD_SUBREAPER writes to a valid stack integer.
        assert_eq!(
            unsafe { libc::prctl(libc::PR_GET_CHILD_SUBREAPER, &mut previous as *mut i32) },
            0,
            "read child-subreaper setting: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: PR_SET_CHILD_SUBREAPER takes an integer, not a pointer.
        assert_eq!(
            unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1) },
            0,
            "set child-subreaper setting: {}",
            std::io::Error::last_os_error()
        );
        Self(previous)
    }
}

impl Drop for Subreaper {
    fn drop(&mut self) {
        // SAFETY: restore this isolated test process's previous integer setting.
        let _ = unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, self.0) };
    }
}

struct ChildCustody(Child);

impl Drop for ChildCustody {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct PinnedChild {
    pid: i32,
    fd: OwnedFd,
    start_ticks: u64,
    reap: bool,
}

impl PinnedChild {
    fn pin(pid: u32) -> Self {
        let (_, _, before) = process_parent_state_start(pid);
        // SAFETY: pidfd_open takes an integer PID and zero flags, no pointers.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        assert!(
            fd >= 0,
            "pidfd_open({pid}): {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: a successful pidfd_open returned this new owned descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(i32::try_from(fd).unwrap()) };
        let (_, _, after) = process_parent_state_start(pid);
        assert_eq!(before, after, "PID {pid} changed identity while pinning");
        Self {
            pid: i32::try_from(pid).unwrap(),
            fd,
            start_ticks: after,
            reap: false,
        }
    }

    fn parent(&self) -> i32 {
        process_parent_state_start(self.pid as u32).0
    }

    fn poll_exit(&self, timeout_ms: i32) -> bool {
        poll_fd(self.fd.as_raw_fd(), libc::POLLIN, timeout_ms)
    }

    fn assert_live(&self) {
        assert!(
            !self.poll_exit(0),
            "child {} exited while its expected parent was alive",
            self.pid
        );
        let (_, state, start) = process_parent_state_start(self.pid as u32);
        assert_ne!(state, 'Z', "child {} is a zombie, not live", self.pid);
        assert_eq!(
            start, self.start_ticks,
            "child PID {} was recycled",
            self.pid
        );
    }

    fn wait_for_sigkill(mut self) {
        assert!(
            self.poll_exit(TIMEOUT_MS),
            "child {} did not die within {TIMEOUT_MS} ms",
            self.pid
        );
        let status = wait_exact(self.pid);
        self.reap = false;
        assert!(
            libc::WIFSIGNALED(status),
            "child {} did not die from a signal: {status:#x}",
            self.pid
        );
        assert_eq!(
            libc::WTERMSIG(status),
            libc::SIGKILL,
            "child {} died from the wrong signal",
            self.pid
        );
    }
}

impl Drop for PinnedChild {
    fn drop(&mut self) {
        if !self.poll_exit(0) {
            // SAFETY: this descriptor pins exactly the owned test descendant;
            // null siginfo and zero flags request an ordinary SIGKILL.
            let result = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    self.fd.as_raw_fd(),
                    libc::SIGKILL,
                    std::ptr::null::<libc::siginfo_t>(),
                    0,
                )
            };
            assert!(
                result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH),
                "kill owned test child {}: {}",
                self.pid,
                std::io::Error::last_os_error()
            );
        }
        if self.reap {
            let _ = wait_exact(self.pid);
        }
    }
}

fn process_parent_state_start(pid: u32) -> (i32, char, u64) {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .unwrap_or_else(|error| panic!("read process {pid} state: {error}"));
    let (_, tail) = stat.rsplit_once(')').expect("process comm terminator");
    let fields: Vec<_> = tail.split_whitespace().collect();
    assert!(fields.len() > 19, "short process stat for {pid}");
    (
        fields[1].parse().unwrap(),
        fields[0].chars().next().unwrap(),
        fields[19].parse().unwrap(),
    )
}

fn poll_fd(fd: i32, events: i16, timeout_ms: i32) -> bool {
    let mut descriptor = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    loop {
        // SAFETY: descriptor points to one initialized pollfd for this call.
        let result = unsafe { libc::poll(&mut descriptor, 1, timeout_ms) };
        if result >= 0 {
            return result > 0;
        }
        let error = std::io::Error::last_os_error();
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::Interrupted,
            "poll descriptor {fd}: {error}"
        );
    }
}

fn read_exact_timeout(reader: &mut (impl Read + AsRawFd), mut bytes: &mut [u8]) {
    while !bytes.is_empty() {
        assert!(
            poll_fd(reader.as_raw_fd(), libc::POLLIN, TIMEOUT_MS),
            "timed out waiting for child protocol bytes"
        );
        match reader.read(bytes) {
            Ok(0) => panic!("child protocol closed before the expected bytes"),
            Ok(count) => bytes = &mut bytes[count..],
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => panic!("read child protocol: {error}"),
        }
    }
}

fn read_marker(stdout: &mut ChildStdout, marker: &str) -> String {
    let mut line = Vec::new();
    loop {
        let mut byte = [0_u8];
        read_exact_timeout(stdout, &mut byte);
        if byte[0] == b'\n' {
            let line_text = String::from_utf8(std::mem::take(&mut line)).unwrap();
            if let Some(start) = line_text.find(marker) {
                return line_text[start + marker.len()..].trim().to_owned();
            }
        } else {
            line.push(byte[0]);
            assert!(line.len() <= 4096, "unbounded child protocol line");
        }
    }
}

fn wait_exact(pid: i32) -> i32 {
    loop {
        let mut status = 0;
        // SAFETY: wait only for the exact owned PID with valid stack status.
        let result = unsafe { libc::waitpid(pid, &mut status, 0) };
        if result == pid {
            return status;
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            panic!("waitpid({pid}): {error}");
        }
    }
}

fn test_name(test: &str) -> &str {
    test.split_once("::").map(|(_, name)| name).unwrap_or(test)
}

/// Collect the isolated scenario's output, bounding a wedged scenario.
///
/// The caller must have spawned `child` as its own process-group leader so the
/// group-wide kill below reaches only that scenario's controller and descendants.
fn output_with_timeout(child: Child) -> std::process::Output {
    let pid = child.id();
    let (sender, receiver) = std::sync::mpsc::channel::<std::io::Result<std::process::Output>>();
    let waiter = std::thread::spawn(move || {
        let _ = sender.send(child.wait_with_output());
    });
    let received = match receiver.recv_timeout(ISOLATED_TIMEOUT) {
        Ok(output) => output,
        Err(RecvTimeoutError::Timeout) => {
            // The unreaped child keeps `pid` reserved, so this cannot reach a
            // recycled group. The killed scenario reports a signal status, which
            // `ran_in_child` rejects: a timeout is never an ordinary pass.
            // SAFETY: `pid` is the unreaped process-group leader spawned by the
            // caller, so `-pid` addresses exactly that scenario's group.
            let _ = unsafe { libc::kill(-(pid as i32), libc::SIGKILL) };
            receiver
                .recv_timeout(ISOLATED_KILL_GRACE)
                .unwrap_or_else(|error| {
                    panic!(
                        "isolated scenario {pid} produced no output within {ISOLATED_KILL_GRACE:?} \
                         after its group was killed: {error}"
                    )
                })
        }
        Err(RecvTimeoutError::Disconnected) => {
            panic!("isolated scenario {pid} waiter exited without a result")
        }
    };
    waiter.join().expect("join isolated scenario waiter");
    received.expect("collect isolated scenario output")
}

/// Run the scenario in a fresh process so its subreaper setting is process-local.
/// A local exact-filter guard avoids an fsio <-> test-support dev cycle.
fn ran_in_child(test: &str) -> bool {
    let name = test_name(test);
    if std::env::var(ISOLATED_ENV).as_deref() == Ok(name) {
        return false;
    }
    let child = Command::new(std::env::current_exe().expect("current test executable"))
        .args([
            "--exact",
            name,
            "--nocapture",
            "--include-ignored",
            "--test-threads=1",
        ])
        .env(ISOLATED_ENV, name)
        .process_group(0)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("isolated process test");
    let output = output_with_timeout(child);
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).contains("test result: ok. 1 passed;"),
        "isolated process test {name} failed with status {:?}: {}{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    true
}

fn role_command(test: &str, role: &str) -> Command {
    let mut command = Command::new(std::env::current_exe().expect("current test executable"));
    command
        .args([
            "--exact",
            test_name(test),
            "--nocapture",
            "--include-ignored",
            "--test-threads=1",
        ])
        .env(ROLE_ENV, role);
    if role != "grandchild" {
        command.process_group(0);
    }
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    command
}

/// Return true when this process is one of the scenario's owned descendants.
fn dispatch_role(test: &str) -> bool {
    match std::env::var(ROLE_ENV).as_deref() {
        Ok("parent") => parent_role(),
        Ok("race-parent") => race_parent_role(test, false),
        Ok("grandchild") => grandchild_role(),
        _ => return false,
    }
    true
}

fn parent_role() {
    if std::env::var_os(EXPECT_PID1_ENV).is_some() {
        // SAFETY: getpid has no pointer arguments or side effects.
        assert_eq!(unsafe { libc::getpid() }, 1, "parent must be live PID 1");
    }
    let mut command = Command::new("/bin/sleep");
    command
        .arg("30")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    set_parent_death_signal(&mut command);
    // Spawn returns after exec, so the guard is installed and the live-parent
    // assertion needs no readiness sleep or user-space race construction.
    let mut child = command.spawn().expect("spawn guarded sleep child");
    let identity = if std::env::var_os(EXPECT_PID1_ENV).is_some() {
        format!(
            "{} {}",
            namespace_outer_pid(),
            namespace_outer_child_pid(child.id())
        )
    } else {
        child.id().to_string()
    };
    let marker = format!("{CHILD_MARKER}{identity}\n");
    write_all_raw(libc::STDOUT_FILENO, marker.as_bytes()).expect("write child marker");

    // The outer test keeps stdin open while checking the live-parent control,
    // then closes it so this parent reaps its own child during orderly cleanup.
    let mut control = [0_u8];
    let _ = std::io::stdin().read(&mut control);
    let _ = child.kill();
    let _ = child.wait();
}

fn namespace_outer_pid() -> u32 {
    let status = std::fs::read_to_string("/proc/self/status").expect("read parent NSpid");
    status
        .lines()
        .find_map(|line| line.strip_prefix("NSpid:"))
        .and_then(|ids| ids.split_whitespace().next())
        .and_then(|pid| pid.parse().ok())
        .expect("outer PID in NSpid")
}

fn namespace_outer_child_pid(pid: u32) -> u32 {
    // SAFETY: pidfd_open interprets pid in the caller's PID namespace.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    assert!(
        fd >= 0,
        "pidfd_open({pid}) in PID-1 parent: {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: a successful pidfd_open returned this new owned descriptor.
    let fd = unsafe { OwnedFd::from_raw_fd(i32::try_from(fd).unwrap()) };
    let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", fd.as_raw_fd()))
        .expect("read child pidfd identity");
    info.lines()
        .find_map(|line| line.strip_prefix("Pid:"))
        .and_then(|ids| ids.split_whitespace().next())
        .and_then(|pid| pid.parse().ok())
        .expect("outer child PID in pidfd info")
}

fn grandchild_role() -> ! {
    let fd = std::env::var(READY_FD_ENV).unwrap().parse::<i32>().unwrap();
    // SAFETY: the parent deliberately made this descriptor inheritable for exec.
    let mut ready = unsafe { File::from_raw_fd(fd) };
    ready.write_all(b"R").unwrap();
    ready.flush().unwrap();
    std::mem::forget(ready);
    loop {
        // SAFETY: pause has no pointer arguments; cleanup uses SIGKILL.
        unsafe { libc::pause() };
    }
}

fn write_all_raw(fd: i32, mut bytes: &[u8]) -> std::io::Result<()> {
    while !bytes.is_empty() {
        let written = if FORCE_RAW_WRITE_ZERO.load(Ordering::Relaxed) {
            0
        } else {
            // SAFETY: bytes is readable for exactly the supplied length.
            unsafe { libc::write(fd, bytes.as_ptr().cast(), bytes.len()) }
        };
        if written > 0 {
            bytes = &bytes[written as usize..];
        } else if written == 0 {
            return Err(std::io::Error::from_raw_os_error(libc::EIO));
        } else {
            let error = std::io::Error::last_os_error();
            if error.kind() != std::io::ErrorKind::Interrupted {
                return Err(error);
            }
        }
    }
    Ok(())
}

fn read_one_raw(fd: i32) -> std::io::Result<()> {
    let mut byte = 0_u8;
    loop {
        // SAFETY: byte is writable for exactly one byte.
        let result = unsafe { libc::read(fd, &mut byte as *mut u8 as *mut _, 1) };
        if result == 1 {
            return Ok(());
        }
        if result == 0 {
            return Err(std::io::Error::from_raw_os_error(libc::EIO));
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

fn race_parent_role(test: &str, force_error: bool) {
    let gate_fd = if force_error {
        READY_FD
    } else {
        std::env::var(GATE_FD_ENV).unwrap().parse::<i32>().unwrap()
    };
    let pid1_only = std::env::var_os(LEGACY_ENV).is_some();
    let mut command = role_command(test, "grandchild");
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .env(READY_FD_ENV, READY_FD.to_string());
    // SAFETY: this hook performs only async-signal-safe descriptor and identity
    // syscalls. The outer test releases the read only after killing and reaping
    // this parent and proving non-PID-1 adoption of the exact child.
    unsafe {
        command.pre_exec(move || {
            if force_error {
                return Err(std::io::Error::from_raw_os_error(libc::EIO));
            }
            let pid = libc::getpid();
            write_all_raw(gate_fd, &pid.to_ne_bytes())?;
            read_one_raw(gate_fd)?;
            if gate_fd != READY_FD {
                if libc::dup2(gate_fd, READY_FD) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                libc::close(gate_fd);
            } else if libc::fcntl(READY_FD, libc::F_SETFD, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    if pid1_only {
        set_pid1_only_parent_death_signal(&mut command);
    } else {
        set_parent_death_signal(&mut command);
    }
    let mut child = command.spawn().expect("spawn synchronized race child");
    // The outer race normally kills this parent before spawn returns. Retain
    // exact-child reaping on the nominal path as well.
    let _ = child.wait();
}

/// The PID-1-only guard, retained only as a known-failing control that shows the race test discriminates.
fn set_pid1_only_parent_death_signal(command: &mut Command) {
    // SAFETY: only async-signal-safe prctl/getppid/raise calls run post-fork.
    unsafe {
        command.pre_exec(|| {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() == 1 {
                libc::raise(libc::SIGKILL);
            }
            Ok(())
        });
    }
}

fn spawn_armed_parent(test: &str) -> (ChildCustody, PinnedChild) {
    let mut parent = ChildCustody(
        role_command(test, "parent")
            .spawn()
            .expect("spawn intermediate parent"),
    );
    let pid = read_marker(parent.0.stdout.as_mut().unwrap(), CHILD_MARKER)
        .parse::<u32>()
        .unwrap();
    let child = PinnedChild::pin(pid);
    assert_eq!(child.parent(), parent.0.id() as i32);
    child.assert_live();
    (parent, child)
}

fn run_pre_arm_race(test: &str, pid1_only: bool) {
    let _subreaper = Subreaper::install();
    let (mut outer_gate, descendant_gate) = UnixStream::pair().expect("race gate");
    // SAFETY: retain this one owned gate descriptor across the two execs.
    assert_eq!(
        unsafe { libc::fcntl(descendant_gate.as_raw_fd(), libc::F_SETFD, 0) },
        0,
        "make race gate inheritable: {}",
        std::io::Error::last_os_error()
    );
    let mut parent_command = role_command(test, "race-parent");
    parent_command.env(GATE_FD_ENV, descendant_gate.as_raw_fd().to_string());
    if pid1_only {
        parent_command.env(LEGACY_ENV, "1");
    }
    let mut parent = ChildCustody(parent_command.spawn().expect("spawn race parent"));
    drop(descendant_gate);

    let mut pid_bytes = [0_u8; std::mem::size_of::<libc::pid_t>()];
    read_exact_timeout(&mut outer_gate, &mut pid_bytes);
    let pid = libc::pid_t::from_ne_bytes(pid_bytes);
    assert!(pid > 0);
    let mut child = PinnedChild::pin(pid as u32);
    assert_eq!(child.parent(), parent.0.id() as i32);
    child.assert_live();

    // The parent is blocked in Command::spawn while its child is before prctl.
    // Reaping it guarantees that the child has been adopted before release.
    parent.0.kill().expect("kill race parent");
    parent.0.wait().expect("reap race parent");
    child.reap = true;
    let expected_adopter = std::process::id() as i32;
    assert_ne!(expected_adopter, 1, "test requires a non-PID-1 subreaper");
    assert_eq!(child.parent(), expected_adopter);
    child.assert_live();

    outer_gate.write_all(&[1]).expect("release race child");
    outer_gate.flush().unwrap();
    if pid1_only {
        // The PID-1-only guard misses this adoption and reaches exec. This control
        // shows the SIGKILL assertion fails when that check is substituted.
        let mut ready = [0_u8];
        read_exact_timeout(&mut outer_gate, &mut ready);
        assert_eq!(ready, [b'R']);
        child.assert_live();
        child.reap = true;
    } else {
        child.wait_for_sigkill();
    }
}

#[test]
fn armed_child_dies_when_expected_parent_is_killed() {
    const TEST: &str = concat!(
        module_path!(),
        "::",
        stringify!(armed_child_dies_when_expected_parent_is_killed)
    );
    if dispatch_role(TEST) {
        return;
    }
    if ran_in_child(TEST) {
        return;
    }
    let _subreaper = Subreaper::install();
    let (mut parent, mut child) = spawn_armed_parent(TEST);
    parent.0.kill().expect("kill expected parent");
    parent.0.wait().expect("reap expected parent");
    child.reap = true;
    child.wait_for_sigkill();
}

#[test]
fn child_stays_alive_while_expected_parent_is_alive() {
    const TEST: &str = concat!(
        module_path!(),
        "::",
        stringify!(child_stays_alive_while_expected_parent_is_alive)
    );
    if dispatch_role(TEST) {
        return;
    }
    if ran_in_child(TEST) {
        return;
    }
    let (mut parent, child) = spawn_armed_parent(TEST);
    assert_eq!(child.parent(), parent.0.id() as i32);
    child.assert_live();
    drop(parent.0.stdin.take());
    let status = parent.0.wait().expect("orderly parent cleanup");
    assert!(status.success(), "parent cleanup failed: {status}");
}

#[test]
fn pre_arm_reparenting_to_non_pid1_subreaper_is_fatal() {
    const TEST: &str = concat!(
        module_path!(),
        "::",
        stringify!(pre_arm_reparenting_to_non_pid1_subreaper_is_fatal)
    );
    if dispatch_role(TEST) {
        return;
    }
    if ran_in_child(TEST) {
        return;
    }
    run_pre_arm_race(TEST, false);
    run_pre_arm_race(TEST, true);
}

#[test]
fn forced_pre_exec_error_is_bounded() {
    const TEST: &str = concat!(
        module_path!(),
        "::",
        stringify!(forced_pre_exec_error_is_bounded)
    );
    if ran_in_child(TEST) {
        return;
    }
    let (reader, writer) = UnixStream::pair().expect("raw error test socket");
    drop(writer);
    begin_allocation_check();
    FORCE_RAW_WRITE_ZERO.store(true, Ordering::Relaxed);
    let write_error = write_all_raw(libc::STDOUT_FILENO, b"x").unwrap_err();
    let read_error = read_one_raw(reader.as_raw_fd()).unwrap_err();
    FORCE_RAW_WRITE_ZERO.store(false, Ordering::Relaxed);
    let allocations = finish_allocation_check();
    assert_eq!(write_error.raw_os_error(), Some(libc::EIO));
    assert_eq!(read_error.raw_os_error(), Some(libc::EIO));
    assert_eq!(allocations, 0, "raw pre-exec error paths allocated");

    let panic = std::panic::catch_unwind(|| race_parent_role(TEST, true)).unwrap_err();
    let text = if let Some(error) = panic.downcast_ref::<std::io::Error>() {
        format!("{error}")
    } else if let Some(error) = panic.downcast_ref::<String>() {
        error.clone()
    } else if let Some(error) = panic.downcast_ref::<&str>() {
        (*error).to_owned()
    } else {
        format!("{panic:?}")
    };
    assert!(text.contains("Input/output error"), "{text}");
}

// The Linux workflow tries to enable unprivileged user namespaces for this
// assertion. A host that still denies them emits an explicit SKIP (not PASS),
// so only an actually executed namespace assertion counts as coverage.
#[test]
#[ignore = "requires an isolated user/PID namespace through unshare"]
fn live_pid1_parent_does_not_trigger_parent_death_guard() {
    const TEST: &str = concat!(
        module_path!(),
        "::",
        stringify!(live_pid1_parent_does_not_trigger_parent_death_guard)
    );
    if dispatch_role(TEST) {
        return;
    }
    if ran_in_child(TEST) {
        return;
    }

    let mut command = Command::new("unshare");
    // A user namespace makes the PID namespace available both to unprivileged
    // callers and to root in containers that forbid a bare PID-namespace unshare.
    command.args(["--user", "--map-root-user", "--pid", "--fork"]);
    command
        .arg(std::env::current_exe().expect("current test executable"))
        .args([
            "--exact",
            test_name(TEST),
            "--nocapture",
            "--include-ignored",
            "--test-threads=1",
        ])
        .env(ROLE_ENV, "parent")
        .env(EXPECT_PID1_ENV, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut namespace = ChildCustody(command.spawn().expect("spawn isolated PID namespace"));
    let identity = read_marker(namespace.0.stdout.as_mut().unwrap(), CHILD_MARKER);
    let mut identity = identity.split_whitespace();
    let parent_pid = identity.next().unwrap().parse::<u32>().unwrap();
    let child_pid = identity.next().unwrap().parse::<u32>().unwrap();
    assert_eq!(identity.next(), None);

    // The parent uses NSpid and pidfd identity through the outer proc mount,
    // so no cross-namespace /proc children lookup is involved.
    let child = PinnedChild::pin(child_pid);
    assert_eq!(child.parent(), parent_pid as i32);
    child.assert_live();
    let (_, parent_state, _) = process_parent_state_start(parent_pid);
    assert_ne!(parent_state, 'Z', "the live PID-1 parent is a zombie");
    assert!(namespace.0.try_wait().unwrap().is_none());

    drop(namespace.0.stdin.take());
    let status = namespace.0.wait().expect("namespace cleanup");
    assert!(status.success(), "PID-1 parent cleanup failed: {status}");
}
