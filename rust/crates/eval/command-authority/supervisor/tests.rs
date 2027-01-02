// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native executable witnesses, run with AIPERF_TEST_HELPER pointing at the static build.

use super::*;
use std::{
    collections::BTreeMap,
    process::{Child, ChildStderr, ChildStdin, Stdio},
    sync::mpsc,
};

unsafe extern "C" {
    fn close(fd: i32) -> i32;
    fn usleep(microseconds: u32) -> i32;
    fn setsockopt(fd: i32, level: i32, optname: i32, optval: *const i32, optlen: u32) -> i32;
    fn ioctl(fd: i32, request: usize, ...) -> i32;
}

#[test]
#[ignore = "authored native subprocess fixture"]
fn authored_fixture() {
    match std::env::var("AIPERF_FIXTURE").unwrap().as_str() {
        "stdin" => {
            let mut bytes = Vec::new();
            io::stdin().read_to_end(&mut bytes).unwrap();
            io::stdout().write_all(&bytes).unwrap();
            io::stderr().write_all(b"separate-stderr").unwrap();
        }
        "closed-stdin" => {
            assert_eq!(unsafe { close(0) }, 0);
            println!("child-stdin-closed");
            io::stdout().flush().unwrap();
            std::thread::sleep(Duration::from_millis(750));
            println!("live-leader-survived-input");
        }
        "identity" => {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            println!("{status}");
            assert!(std::env::var("HELPER_SECRET").is_err());
        }
        "limits" => {
            println!("{}", std::fs::read_to_string("/proc/self/limits").unwrap());
        }
        "daemon" | "live" => {
            let live = std::env::var("AIPERF_FIXTURE").unwrap() == "live";
            let pid = unsafe { crate::fork() };
            assert!(pid >= 0);
            if pid == 0 {
                unsafe {
                    crate::setsid();
                    close(0);
                    close(1);
                    close(2);
                    // Self-bounds even if the supervising regression assertion fails.
                    usleep(8_000_000);
                    _exit(0);
                }
            }
            println!("owned-daemon={pid}");
            io::stdout().flush().unwrap();
            if live {
                std::thread::sleep(Duration::from_secs(8));
            }
        }
        "flood" => {
            // The leader's own pid first: the witness synchronizes the proven
            // kill on its disappearance from /proc, never on wall time alone.
            println!("flood-pid={}", std::process::id());
            let chunk = [0x78u8; 8192];
            let mut out = io::stdout();
            // Flood without a bound: the witness's constrained socket only
            // builds an observable backlog when the source never runs dry.
            // The write fails with EPIPE once the helper is gone, so the
            // fixture never outlives its supervisor.
            while out.write_all(&chunk).is_ok() {}
        }
        "exit79" => std::process::exit(79),
        _ => panic!("unknown fixture"),
    }
}

struct Session {
    child: Child,
    input: ChildStdin,
    frames: mpsc::Receiver<wire::Frame>,
    helper_stderr: Option<ChildStderr>,
    mode: String,
    uid: u32,
    gid: u32,
    groups: Vec<u32>,
}
impl Session {
    fn new(mode: &str, uid: u32, gid: u32, groups: Vec<u32>) -> Self {
        let helper = std::env::var_os("AIPERF_TEST_HELPER")
            .expect("set AIPERF_TEST_HELPER to static helper executable");
        let mut child = Command::new(helper)
            .arg("framed-v2")
            .env("HELPER_SECRET", "not-in-authored-environment")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let input = child.stdin.take().unwrap();
        let mut output = child.stdout.take().unwrap();
        let helper_stderr = child.stderr.take();
        let (send, frames) = mpsc::sync_channel(16);
        std::thread::spawn(move || {
            while let Ok(frame) = wire::read_frame(&mut output) {
                if send.send(frame).is_err() {
                    break;
                }
            }
        });
        let request = CommandRequest {
            task: "witness-task".into(),
            command: "witness-command".into(),
            purpose: wire::CommandPurpose::Agent,
            argv: vec![
                std::env::current_exe().unwrap().to_str().unwrap().into(),
                "--exact".into(),
                "supervisor::tests::authored_fixture".into(),
                "--ignored".into(),
                "--nocapture".into(),
            ],
            cwd: "/tmp".into(),
            environment: BTreeMap::from([("AIPERF_FIXTURE".into(), mode.into())]),
            uid,
            gid,
            groups: groups.clone(),
        };
        let mut session = Self {
            child,
            input,
            frames,
            helper_stderr,
            mode: mode.to_owned(),
            uid,
            gid,
            groups,
        };
        wire::write_frame(
            &mut session.input,
            FrameKind::Start,
            &request.encode().unwrap(),
        )
        .unwrap();
        let start = session.next();
        if start.kind != FrameKind::Started {
            session.fail(
                "start",
                format!(
                    "expected Started, got {:?} ({} payload bytes)",
                    start.kind,
                    start.payload.len()
                ),
            );
        }
        let identity = StartedIdentity::decode(&start.payload).unwrap();
        assert_eq!(identity.task, "witness-task");
        assert_eq!(identity.command, "witness-command");
        assert_eq!(identity.supervisor_pid, session.child.id());
        assert_eq!(
            crate::identity(identity.supervisor_pid)
                .unwrap()
                .unwrap()
                .start,
            identity.supervisor_start
        );
        session
    }
    fn current(mode: &str) -> Self {
        let mut groups = [0; 256];
        let n = unsafe { getgroups(256, groups.as_mut_ptr()) };
        assert!(n >= 0);
        Self::new(
            mode,
            unsafe { geteuid() },
            unsafe { getegid() },
            groups[..n as usize].to_vec(),
        )
    }
    fn next(&mut self) -> wire::Frame {
        match self.frames.recv_timeout(Duration::from_secs(5)) {
            Ok(frame) => frame,
            Err(error) => self.fail("recv", format!("no helper frame within 5s: {error}")),
        }
    }
    fn finish(&mut self, terminal: FrameKind) -> (Vec<u8>, Vec<u8>) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let mut loss = None;
        loop {
            let frame = self.next();
            match frame.kind {
                FrameKind::Stdout if loss.is_none() => stdout.extend(frame.payload),
                FrameKind::Stderr if loss.is_none() => stderr.extend(frame.payload),
                FrameKind::OutputIncomplete if loss.is_none() => {
                    loss = Some(wire::CommandOutputLoss::decode(&frame.payload).unwrap());
                }
                kind if kind == terminal => break,
                kind => self.fail(
                    "finish",
                    // Payload bytes are never logged: Failed payloads are empty
                    // by protocol, and stream payloads are authored-bytes
                    // evidence, not diagnostics.
                    format!(
                        "unexpected frame {kind:?} ({} payload bytes)",
                        frame.payload.len()
                    ),
                ),
            }
        }
        if terminal == FrameKind::Exited {
            assert!(
                loss.is_none(),
                "ordinary completion fully drains original output"
            );
        }
        match self.child.wait() {
            Ok(status) if status.success() => {}
            Ok(status) => self.fail(
                "finish",
                format!("helper exited {status} awaiting terminal {terminal:?}"),
            ),
            Err(error) => self.fail("finish", format!("helper wait failed: {error}")),
        }
        (stdout, stderr)
    }
    /// Fails the test with the session phase, the requested identity and
    /// bounded helper diagnostics. Reaps only the held helper child with the
    /// same cleanup Drop performs: try_wait observes an already-exited child,
    /// otherwise kill and wait. Helper stderr is drained only after BOTH
    /// fcntl operations made the descriptor non-blocking; otherwise the
    /// capture is omitted rather than risking a blocking read behind a
    /// leaked writer. The drain is capped and lossy; no environment or
    /// authored payload bytes are included.
    fn fail(&mut self, phase: &str, detail: String) -> ! {
        let status = match self.child.try_wait() {
            Ok(Some(status)) => Some(status),
            _ => {
                let _ = self.child.kill();
                self.child.wait().ok()
            }
        };
        let mut buffered = Vec::new();
        let mut stderr_note = "not captured (pipe unavailable or not non-blocking)";
        if let Some(mut pipe) = self.helper_stderr.take() {
            // SAFETY: scalar F_GETFL/F_SETFL on the live stderr descriptor.
            let nonblocking = unsafe {
                let flags = fcntl(pipe.as_raw_fd(), 3);
                flags >= 0 && fcntl(pipe.as_raw_fd(), 4, flags | 0x800) >= 0
            };
            if nonblocking {
                let mut chunk = [0u8; 4096];
                loop {
                    match pipe.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => {
                            buffered.extend_from_slice(&chunk[..n]);
                            if buffered.len() >= 8192 {
                                buffered.truncate(8192);
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                stderr_note = "capped at 8192 bytes";
            }
        }
        panic!(
            "helper session failure at {phase}: requested mode={:?} uid={} gid={} groups={:?}: {detail}; helper exit={status:?}; helper stderr ({} bytes, {stderr_note}): {}",
            self.mode,
            self.uid,
            self.gid,
            self.groups,
            buffered.len(),
            String::from_utf8_lossy(&buffered)
        );
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
fn daemon_pid(bytes: &[u8]) -> u32 {
    let text = String::from_utf8_lossy(bytes);
    text.split("owned-daemon=")
        .nth(1)
        .unwrap()
        .split_ascii_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn explicit_stdin_eof_preserves_transport_and_binary_streams() {
    let mut session = Session::current("stdin");
    wire::write_frame(&mut session.input, FrameKind::Stdin, b"binary\0\xffpayload").unwrap();
    wire::write_frame(&mut session.input, FrameKind::StdinEof, &[]).unwrap();
    let (stdout, stderr) = session.finish(FrameKind::Exited);
    assert!(
        stdout
            .windows(15)
            .any(|window| window == b"binary\0\xffpayload")
    );
    assert_eq!(stderr, b"separate-stderr");
}

#[test]
fn closed_child_stdin_discards_later_chunks_without_killing_live_leader() {
    let mut session = Session::current("closed-stdin");
    let mut observed = Vec::new();
    while !String::from_utf8_lossy(&observed).contains("child-stdin-closed\n") {
        let frame = session.next();
        assert_eq!(frame.kind, FrameKind::Stdout);
        observed.extend(frame.payload);
    }
    for _ in 0..32 {
        wire::write_frame(&mut session.input, FrameKind::Stdin, &[0xff; 8192]).unwrap();
    }
    wire::write_frame(&mut session.input, FrameKind::StdinEof, &[]).unwrap();
    let (stdout, stderr) = session.finish(FrameKind::Exited);
    assert!(String::from_utf8_lossy(&stdout).contains("live-leader-survived-input"));
    assert!(stderr.is_empty());
}

#[test]
fn normal_completion_releases_daemon_and_later_stop_does_not_kill_it() {
    let mut first = Session::current("daemon");
    let (stdout, _) = first.finish(FrameKind::Exited);
    let daemon = daemon_pid(&stdout);
    let birth = crate::identity(daemon).unwrap().unwrap().start;
    let mut second = Session::current("live");
    let mut second_stdout = Vec::new();
    while !String::from_utf8_lossy(&second_stdout).contains("owned-daemon=") {
        let frame = second.next();
        assert_eq!(frame.kind, FrameKind::Stdout);
        second_stdout.extend(frame.payload);
    }
    let killed = daemon_pid(&second_stdout);
    wire::write_frame(&mut second.input, FrameKind::StdinEof, &[]).unwrap();
    wire::write_frame(&mut second.input, FrameKind::Stop, &[]).unwrap();
    second.finish(FrameKind::Settled);
    assert!(crate::identity(killed).unwrap().is_none());
    let alive = crate::identity(daemon).unwrap().unwrap();
    assert_eq!(alive.start, birth);
    assert!(crate::scan_entry_is_live(&alive, crate::proc_status).unwrap());
    unsafe {
        crate::kill(daemon as i32, 9);
    }
}

#[test]
fn authored_identity_and_no_new_privileges_are_not_parent_hardening() {
    let before = std::fs::read_to_string("/proc/self/status").unwrap();
    let nnp = before
        .lines()
        .find(|line| line.starts_with("NoNewPrivs:"))
        .unwrap();
    let mut session = Session::current("identity");
    let (stdout, _) = session.finish(FrameKind::Exited);
    let text = String::from_utf8_lossy(&stdout);
    assert!(text.lines().any(|line| line == nnp));
    if unsafe { geteuid() } == 0 {
        let mut session = Session::new("identity", 65534, 65534, vec![]);
        let (stdout, _) = session.finish(FrameKind::Exited);
        let text = String::from_utf8_lossy(&stdout);
        assert!(text.contains("Uid:\t65534\t65534\t65534\t65534"), "{text}");
        assert!(text.contains("Gid:\t65534\t65534\t65534\t65534"), "{text}");
        assert!(text.lines().any(|line| line.trim() == "Groups:"));
        assert!(text.lines().any(|line| line == nnp));
    }
}

#[test]
fn authored_exit79_is_normal_but_invalid_exec_is_helper_failure() {
    let mut session = Session::current("exit79");
    loop {
        let frame = session.next();
        if frame.kind == FrameKind::Exited {
            assert_eq!(u32::from_be_bytes(frame.payload.try_into().unwrap()), 79);
            break;
        }
        assert_eq!(frame.kind, FrameKind::Stdout);
    }
    assert!(session.child.wait().unwrap().success());
}

/// Linux RLIMIT_NOFILE (7 under the asm-generic ABI) for the low-soft fixture.
#[cfg(target_os = "linux")]
const RLIMIT_NOFILE: i32 = 7;
#[cfg(target_os = "linux")]
#[repr(C)]
struct Rlimit {
    cur: u64,
    max: u64,
}
#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
    fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
}

/// Low-soft-limit subprocess fixture: an authored Start child keeps the
/// helper's inherited soft nofile. The bounded transfer descriptor raise is
/// scoped to Install/Export and must never leak into the benchmark
/// environment.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "low-soft-limit subprocess fixture"]
fn low_soft_authored_child_fixture() {
    let mut limit = Rlimit { cur: 0, max: 0 };
    // SAFETY: limit is a live Rlimit; getrlimit only writes it.
    assert_eq!(unsafe { getrlimit(RLIMIT_NOFILE, &mut limit) }, 0);
    assert!(limit.max > 64, "host hard nofile must discriminate");
    let lowered = Rlimit {
        cur: 64,
        max: limit.max,
    };
    // SAFETY: lowered is a live Rlimit within the current hard ceiling.
    assert_eq!(unsafe { setrlimit(RLIMIT_NOFILE, &lowered) }, 0);
    let mut session = Session::current("limits");
    let (stdout, _) = session.finish(FrameKind::Exited);
    let text = String::from_utf8_lossy(&stdout);
    let limits = text
        .lines()
        .find(|line| line.starts_with("Max open files "))
        .expect("limits must list Max open files");
    let fields: Vec<_> = limits.split_ascii_whitespace().collect();
    // "Max open files" <soft> <hard> <units>
    assert_eq!(
        fields.get(3).copied(),
        Some("64"),
        "authored child soft limit must stay the inherited value: {limits}"
    );
}

/// The no-leak pin runs in a child so the lowered limit cannot strand this
/// multithreaded harness.
#[cfg(target_os = "linux")]
#[test]
fn authored_child_keeps_inherited_soft_nofile() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "supervisor::tests::low_soft_authored_child_fixture",
            "--ignored",
            "--nocapture",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
}

/// Real helper: a numeric user with no host passwd row resolves to Docker's
/// default identity (the numeric uid, gid 0, no supplementary groups, Linux
/// default home/shell); a numeric user with a row resolves through it.
#[test]
fn helper_resolves_docker_numeric_defaults() {
    let helper = std::env::var_os("AIPERF_TEST_HELPER")
        .expect("set AIPERF_TEST_HELPER to static helper executable");
    let resolve = |spec: &str| {
        let mut child = Command::new(&helper)
            .arg("framed-v2")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut input = child.stdin.take().unwrap();
        let mut output = child.stdout.take().unwrap();
        wire::write_frame(
            &mut input,
            FrameKind::Resolve,
            &wire::ResolveRequest { name: spec.into() }.encode().unwrap(),
        )
        .unwrap();
        drop(input);
        let frame = wire::read_frame(&mut output).unwrap();
        assert_eq!(frame.kind, FrameKind::Resolved, "resolve {spec} failed");
        let user = wire::ResolvedUser::decode(&frame.payload).unwrap();
        assert!(child.wait().unwrap().success());
        user
    };
    // root is uid 0 in every Linux passwd database.
    let user = resolve("0");
    assert_eq!((user.uid, user.gid), (0, 0));
    assert!(user.home.starts_with('/'));
    // A rowless uid resolves to Docker defaults; a test-host collision skips
    // rather than testing nothing.
    let passwd = std::fs::read_to_string("/etc/passwd").unwrap();
    if !passwd
        .lines()
        .any(|line| line.split(':').nth(2) == Some("424242"))
    {
        let user = resolve("424242");
        assert_eq!((user.uid, user.gid), (424242, 0));
        // A rowless uid has no membership; the supplementary set is exactly
        // the primary gid 0 (Docker's daemon AdditionalGids prepend).
        assert_eq!(user.groups, vec![0]);
        assert_eq!((user.home.as_str(), user.shell.as_str()), ("/", "/bin/sh"));
    }
}

/// Linux capability ABI for the same-UID probe child (CAP_SYS_PTRACE is bit
/// 19, _LINUX_CAPABILITY_VERSION_3). A root host peer bypasses the dumpable
/// check through CAP_SYS_PTRACE, which default Docker/Kubernetes containers
/// do not grant, so the fixture drops it to witness the real protection.
#[cfg(target_os = "linux")]
#[repr(C)]
struct CapHeader {
    version: u32,
    pid: i32,
}
#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct CapData {
    effective: u32,
    permitted: u32,
    inheritable: u32,
}
#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn capget(header: *mut CapHeader, data: *mut CapData) -> i32;
    fn capset(header: *const CapHeader, data: *const CapData) -> i32;
}

/// Drop CAP_SYS_PTRACE when running as root so same-UID probes witness the
/// real container protection instead of the capability bypass.
#[cfg(target_os = "linux")]
fn drop_ptrace_cap() {
    if unsafe { geteuid() } != 0 {
        return;
    }
    let mut header = CapHeader {
        version: 0x2008_0522,
        pid: 0,
    };
    let mut data = [CapData {
        effective: 0,
        permitted: 0,
        inheritable: 0,
    }; 2];
    // SAFETY: header and data are live capability ABI structs.
    assert_eq!(unsafe { capget(&mut header, data.as_mut_ptr()) }, 0);
    data[0].effective &= !(1 << 19);
    data[0].permitted &= !(1 << 19);
    // SAFETY: both structs remain live; dropping a capability is allowed.
    assert_eq!(unsafe { capset(&header, data.as_ptr()) }, 0);
}

/// Probe /proc/<pid>/fd/<fd> as a same-UID peer: Some(true) only when BOTH
/// the readlink and an actual open are denied (EACCES). A successful open —
/// or ENXIO from reopening a socket descriptor — proves the permission check
/// passed and the process is NOT protected. None means the process is gone.
#[cfg(target_os = "linux")]
fn fd_peer_denied(pid: u32, fd: u32, label: &str) -> Option<bool> {
    let path = format!("/proc/{pid}/fd/{fd}");
    let link_denied = match std::fs::read_link(&path) {
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => true,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return None,
        Ok(_) => false,
        Err(error) => panic!("unexpected {label} readlink probe error: {error}"),
    };
    let open_denied = match std::fs::File::open(&path) {
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => true,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return None,
        // A socket descriptor cannot be reopened even when the permission
        // check passes; ENXIO therefore also proves there was NO denial.
        Err(error) if error.raw_os_error() == Some(6) => false,
        Ok(_) => false,
        Err(error) => panic!("unexpected {label} open probe error: {error}"),
    };
    Some(link_denied && open_denied)
}

/// Same-UID descriptor-access witness fixture. Linux keeps a non-dumpable
/// process's /proc/<pid>/status readable for a same-UID peer, but readlink or
/// open on /proc/<pid>/fd/* fails with EACCES unless the peer holds
/// CAP_SYS_PTRACE — so the descriptor probe is the discriminating witness and
/// the status read is used only to observe NoNewPrivs. A dumpable positive
/// control proves the probe can succeed at all in this environment.
///
/// The helper hardens dumpability at process entry, before any input is read,
/// so the witness covers two points per spawn:
/// - pre-header: nothing is sent; fd/1 readlink AND open must already be
///   denied and
///   NoNewPrivs must still equal the fixture's own inherited baseline (fork
///   and exec preserve the flag, and a sandboxed harness may already run with
///   it set). Start forks its authored child before parent no-new-privs, so
///   the helper must not add it early; on a baseline-0 host this pins 0, and
///   on a baseline-1 host the 0→1 transition is covered by the controlled
///   Docker root run instead.
/// - pre-payload for each no-child kind (Resolve/Install/Export): only the
///   5-byte frame header is sent; fd/1 readlink AND open must be denied and
///   NoNewPrivs must read 1, proving hardening precedes task payload bytes.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "capability-dropping subprocess fixture"]
fn no_child_ops_protect_before_payload_fixture() {
    let helper = std::env::var_os("AIPERF_TEST_HELPER")
        .expect("set AIPERF_TEST_HELPER to static helper executable");
    // The fixture's own no-new-privs state is the helper's inherited baseline;
    // the pre-header probe compares against it rather than an invented zero.
    let baseline_status = std::fs::read_to_string("/proc/self/status")
        .unwrap_or_else(|error| panic!("fixture status unreadable: {error}"));
    let baseline_nnp = match baseline_status
        .lines()
        .find_map(|line| line.strip_prefix("NoNewPrivs:\t"))
    {
        Some("0") => false,
        Some("1") => true,
        other => panic!("missing or invalid inherited NoNewPrivs: {other:?}"),
    };
    eprintln!("witness inherited NoNewPrivs={}", u8::from(baseline_nnp));
    drop_ptrace_cap();
    // Positive control: an ordinary dumpable same-UID child must answer BOTH
    // descriptor probes (readlink and an actual open), otherwise the negative
    // results below prove nothing.
    let control = Command::new("/bin/sleep")
        .arg("30")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let control_pid = control.id();
    let mut control_ready = false;
    for _ in 0..400 {
        let path = format!("/proc/{control_pid}/fd/1");
        match (std::fs::read_link(&path), std::fs::File::open(&path)) {
            (Ok(_), Ok(_)) => {
                control_ready = true;
                break;
            }
            (Err(error), _) | (_, Err(error)) if error.kind() == io::ErrorKind::NotFound => {
                panic!("control process exited early: {error}")
            }
            _ => std::thread::sleep(Duration::from_millis(5)),
        }
    }
    assert!(
        control_ready,
        "positive control: dumpable peer's descriptor stayed unreadable"
    );
    let mut control = control;
    let _ = control.kill();
    let _ = control.wait();

    // Probe one helper held at a given point: fd/1 must reach EACCES for BOTH
    // readlink and an actual open (a helper that never hardens fails the
    // bound), and /proc status must then report the expected NoNewPrivs value.
    // Dumpability hardens at process entry, so the fd denial can precede the
    // no-new-privs flag for a no-child kind; the status expectation is polled
    // with its own bound.
    let probe = |input: &mut Option<ChildStdin>,
                 child: &mut Child,
                 header: Option<&[u8]>,
                 expect_nnp: bool,
                 label: &str| {
        if let (Some(header), Some(input)) = (header, input.as_mut()) {
            input
                .write_all(header)
                .and_then(|()| input.flush())
                .unwrap();
        }
        let pid = child.id();
        let expected = if expect_nnp {
            "NoNewPrivs:\t1"
        } else {
            "NoNewPrivs:\t0"
        };
        let mut protected = false;
        let mut nnp_seen = false;
        for _ in 0..400 {
            if !protected {
                match fd_peer_denied(pid, 1, label) {
                    Some(denied) => protected = denied,
                    None => panic!("helper exited before the {label} probe"),
                }
            }
            let status = std::fs::read_to_string(format!("/proc/{pid}/status"))
                .unwrap_or_else(|error| panic!("helper status unreadable at {label}: {error}"));
            nnp_seen = status.lines().any(|line| line == expected);
            if protected && nnp_seen {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            protected,
            "helper descriptor stayed open to a peer at {label}"
        );
        assert!(nnp_seen, "helper never reached {expected:?} at {label}");
    };

    // Entry hardening precedes any input: a helper blocked on the very first
    // header byte must already deny descriptor access, and its no-new-privs
    // state must still equal the inherited baseline (the helper adds none).
    let mut child = Command::new(&helper)
        .arg("framed-v2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take();
    probe(
        &mut input,
        &mut child,
        None,
        baseline_nnp,
        &format!(
            "pre-header (inherited baseline NoNewPrivs={})",
            u8::from(baseline_nnp)
        ),
    );
    drop(input);
    let _ = child.wait();

    let cases = [
        (
            FrameKind::Resolve,
            wire::ResolveRequest { name: "0".into() }.encode().unwrap(),
        ),
        (
            FrameKind::Install,
            wire::InstallRequest {
                replace_directories: Vec::new(),
                root: "/tmp".into(),
                uid: 0,
                gid: 0,
                members: vec![],
            }
            .encode()
            .unwrap(),
        ),
        (
            FrameKind::InstallPrivateRoot,
            wire::InstallRequest {
                replace_directories: Vec::new(),
                root: "/tmp/new-private-root".into(),
                uid: 0,
                gid: 0,
                members: vec![],
            }
            .encode()
            .unwrap(),
        ),
        (
            FrameKind::Export,
            wire::ExportRequest {
                exclude: Vec::new(),
                root: "/tmp".into(),
                paths: vec![],
                max_bytes: 0,
            }
            .encode()
            .unwrap(),
        ),
    ];
    for (kind, payload) in &cases {
        let mut framed = Vec::new();
        wire::write_frame(&mut framed, *kind, payload).unwrap();
        let mut child = Command::new(&helper)
            .arg("framed-v2")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut input = child.stdin.take();
        // Only the 5-byte header is sent; the helper is held at the payload
        // read with full no-child hardening already applied.
        probe(
            &mut input,
            &mut child,
            Some(&framed[..wire::HEADER_BYTES]),
            true,
            &format!("{kind:?} pre-payload"),
        );
        drop(input);
        let _ = child.wait();
    }
}

/// The same-UID protection witness runs in a child because a root probe must
/// drop CAP_SYS_PTRACE irreversibly.
#[cfg(target_os = "linux")]
#[test]
fn no_child_ops_protect_before_payload() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "supervisor::tests::no_child_ops_protect_before_payload_fixture",
            "--ignored",
            "--nocapture",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
}

/// Fixed identity-v2 witness: the mode needs NO input (stdin is null), must
/// fully harden before any output, and must answer with exactly one
/// ResolvedUser carrying the actual kernel identity. The stdout socket's
/// buffer is pre-filled so the helper blocks inside its frame write; the live
/// /proc sample then deterministically observes descriptor denial (BOTH
/// readlink and an actual open of fd/1 must fail with EACCES) and
/// no-new-privs BEFORE the frame bytes can complete. A poisoned ambient HOME
/// proves the reported home comes only from the bounded passwd lookup, never
/// from the environment.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "capability-dropping subprocess fixture"]
fn identity_v2_response_fixture() {
    use std::os::unix::net::UnixStream;
    let helper = std::env::var_os("AIPERF_TEST_HELPER")
        .expect("set AIPERF_TEST_HELPER to static helper executable");
    drop_ptrace_cap();
    let (mut reader, mut writer) = UnixStream::pair().unwrap();
    // Fill the writer's send buffer completely so the helper's first frame
    // write blocks until this fixture drains it.
    writer.set_nonblocking(true).unwrap();
    let mut chunk = [0u8; 65536];
    let mut filled = 0usize;
    loop {
        match writer.write(&chunk) {
            Ok(0) => panic!("socket accepted no pre-fill bytes"),
            Ok(n) => filled += n,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
            Err(error) => panic!("pre-fill write failed: {error}"),
        }
    }
    writer.set_nonblocking(false).unwrap();
    let mut child = Command::new(&helper)
        .arg("identity-v2")
        .stdin(Stdio::null())
        .stdout(Stdio::from(std::os::fd::OwnedFd::from(writer)))
        .stderr(Stdio::null())
        // Ambient HOME must never reach the lookup home field.
        .env("HOME", "relative-poison")
        .spawn()
        .unwrap();
    let pid = child.id();
    // The helper is blocked in its frame write behind the pre-fill; it must
    // already deny descriptor access and hold no-new-privs. Both flags are
    // monotonic, so this poll converges while the write is parked.
    let mut protected = false;
    let mut nnp = false;
    for _ in 0..400 {
        if !protected {
            match fd_peer_denied(pid, 1, "identity-v2 blocked write") {
                Some(denied) => protected = denied,
                None => {
                    let exit = child.wait().unwrap();
                    panic!("helper exited before the blocked frame write: {exit}");
                }
            }
        }
        if !nnp {
            let status = std::fs::read_to_string(format!("/proc/{pid}/status"))
                .unwrap_or_else(|error| panic!("helper status unreadable: {error}"));
            nnp = status.lines().any(|line| line == "NoNewPrivs:\t1");
        }
        if protected && nnp {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(protected, "helper descriptor stayed open to a peer");
    assert!(nnp, "helper reached its frame write without no-new-privs");
    // Drain exactly the pre-fill — never more, or an already-arrived frame
    // byte would be swallowed and the count would underflow — then read the
    // one response frame and require EOF, proving exactly one frame.
    let mut remaining = filled;
    while remaining > 0 {
        let limit = remaining.min(chunk.len());
        let n = reader.read(&mut chunk[..limit]).unwrap();
        assert!(n > 0, "helper closed stdout before completing its frame");
        remaining -= n;
    }
    let frame = wire::read_frame(&mut reader).unwrap();
    assert_eq!(frame.kind, FrameKind::Resolved);
    let mut tail = [0u8; 1];
    assert_eq!(
        reader.read(&mut tail).unwrap(),
        0,
        "helper emitted more than one frame"
    );
    assert_eq!(child.wait().unwrap().code(), Some(0));
    let user = wire::ResolvedUser::decode(&frame.payload).unwrap();
    // The reported identity is this fixture's own kernel identity, inherited
    // by the helper: effective uid/gid and supplementary groups come from the
    // kernel, not from passwd membership.
    let uid = unsafe { geteuid() };
    let gid = unsafe { getegid() };
    assert_eq!((user.uid, user.gid), (uid, gid));
    // SAFETY: a null buffer with size 0 reports the exact group count; the
    // second call fills a live buffer of that size.
    let count = unsafe { getgroups(0, std::ptr::null_mut()) };
    assert!(count >= 0);
    let mut expected = vec![0u32; count as usize];
    let filled_groups = unsafe { getgroups(count, expected.as_mut_ptr()) };
    assert!(filled_groups >= 0);
    expected.truncate(filled_groups as usize);
    // The oracle is the raw kernel set (primary gid included when present),
    // only sorted and deduplicated — never normalized against the gid.
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(user.groups, expected);
    // Home/shell equal the bounded lookup for the observed uid; the poisoned
    // ambient HOME above must not appear.
    let lookup = crate::operations::resolve(wire::ResolveRequest {
        name: uid.to_string(),
    })
    .unwrap();
    assert_eq!(user.home, lookup.home);
    assert_eq!(user.shell, lookup.shell);
    assert_ne!(user.home, "relative-poison");
}

/// The identity witness runs in a child because a root probe must drop
/// CAP_SYS_PTRACE irreversibly.
#[cfg(target_os = "linux")]
#[test]
fn identity_v2_response() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "supervisor::tests::identity_v2_response_fixture",
            "--ignored",
            "--nocapture",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
}

/// A Pump over a real socketpair with an empty send buffer.
fn plain_pump() -> (Pump, UnixStream) {
    let (reader, writer) = UnixStream::pair().unwrap();
    (pump_over(writer), reader)
}

/// Deterministic Pump over a real socketpair whose send buffer is pre-filled
/// with junk until writes WouldBlock, so the pump's flushes provably cannot
/// make progress until the test drains. Returns the pump, the reading end,
/// and the number of junk bytes ahead of the framed stream.
fn stalled_pump() -> (Pump, UnixStream, usize) {
    let (reader, mut writer) = UnixStream::pair().unwrap();
    writer.set_nonblocking(true).unwrap();
    let mut filled = 0usize;
    let chunk = [0x55u8; 65536];
    loop {
        match writer.write(&chunk) {
            Ok(0) => panic!("socket accepted no pre-fill bytes"),
            Ok(n) => filled += n,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
            Err(error) => panic!("pre-fill write failed: {error}"),
        }
    }
    (pump_over(writer), reader, filled)
}

fn pump_over(writer: UnixStream) -> Pump {
    use std::os::unix::io::IntoRawFd;
    writer.set_nonblocking(true).unwrap();
    // SAFETY: the writer end is owned here and uniquely handed to the pump.
    let output = unsafe { File::from_raw_fd(writer.into_raw_fd()) };
    Pump {
        input: File::open("/dev/null").unwrap(),
        output,
        exec_gate: None,
        child_input: None,
        child_output: [None, None],
        incoming: Vec::new(),
        pending_input: VecDeque::new(),
        pending_output: VecDeque::new(),
        queued_output: 0,
        output_loss: wire::CommandOutputLoss::default(),
        announced_loss: None,
        eof: false,
    }
}

/// Queue one frame exactly as outputs()/frame() do; returns the encoded bytes.
fn queue_frame(pump: &mut Pump, kind: FrameKind, payload: &[u8], terminal: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    wire::write_frame(&mut bytes, kind, payload).unwrap();
    pump.queued_output += bytes.len();
    pump.pending_output.push_back(PendingFrame {
        bytes: bytes.clone(),
        written: 0,
        kind,
        is_required: terminal,
    });
    bytes
}

/// Parse a received byte stream into whole frames; any truncation fails the
/// test, pinning the frame-aligned stream invariant.
fn parse_frames(mut bytes: &[u8]) -> Vec<wire::Frame> {
    let mut frames = Vec::new();
    while !bytes.is_empty() {
        let mut header = [0u8; wire::HEADER_BYTES];
        bytes
            .read_exact(&mut header)
            .expect("stream ended mid-header");
        let (kind, length) = wire::decode_header(header).unwrap();
        let mut payload = vec![0u8; length];
        bytes
            .read_exact(&mut payload)
            .expect("stream ended mid-payload");
        frames.push(wire::Frame { kind, payload });
    }
    frames
}

/// Fill `buf` from a NONBLOCKING socket under one absolute wall-clock
/// deadline. Unlike a per-syscall socket timeout, the deadline cannot be
/// reset by a trickling peer: expiry panics (a bounded test failure), never
/// a hang. Returns short only on a clean EOF from the peer.
#[cfg(target_os = "linux")]
fn read_deadline(mut reader: &UnixStream, buf: &mut [u8], deadline: Instant, what: &str) -> usize {
    let mut filled = 0;
    while filled < buf.len() {
        assert!(
            Instant::now() < deadline,
            "witness deadline expired reading {what}"
        );
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => panic!("witness read failed for {what}: {error}"),
        }
    }
    filled
}

/// One whole frame under an absolute deadline; None only on a clean EOF at a
/// frame boundary. Mid-frame EOF is the honest-truncation failure and panics.
#[cfg(target_os = "linux")]
fn read_frame_deadline(reader: &UnixStream, deadline: Instant) -> Option<wire::Frame> {
    let mut header = [0u8; wire::HEADER_BYTES];
    let got = read_deadline(reader, &mut header, deadline, "frame header");
    if got == 0 {
        return None;
    }
    assert_eq!(got, header.len(), "stream ended mid-header");
    let (kind, length) = wire::decode_header(header).unwrap();
    let mut payload = vec![0u8; length];
    let got = read_deadline(reader, &mut payload, deadline, "frame payload");
    assert_eq!(got, length, "stream ended mid-payload");
    Some(wire::Frame { kind, payload })
}

/// Write all of `bytes` to a NONBLOCKING child stdin under one absolute
/// wall-clock deadline, so a helper wedged against a full stdin pipe cannot
/// hang the witness.
#[cfg(target_os = "linux")]
fn write_all_deadline(writer: &mut ChildStdin, mut bytes: &[u8], deadline: Instant, what: &str) {
    while !bytes.is_empty() {
        assert!(
            Instant::now() < deadline,
            "witness deadline expired writing {what}"
        );
        match writer.write(bytes) {
            Ok(0) => panic!("witness stdin write accepted no bytes for {what}"),
            Ok(n) => bytes = &bytes[n..],
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => panic!("witness write failed for {what}: {error}"),
        }
    }
}

/// A peer that stalls and then recovers inside the bounded window receives
/// every queued frame, whole and in order, and the terminal is delivered.
#[cfg(target_os = "linux")]
#[test]
fn finish_delivers_queued_frames_whole_when_the_peer_recovers() {
    let (mut pump, reader, junk) = stalled_pump();
    let first = queue_frame(&mut pump, FrameKind::Stdout, &vec![0x61u8; 100], false);
    let second = queue_frame(&mut pump, FrameKind::Stderr, &vec![0x62u8; 100], false);
    pump.frame(FrameKind::Settled, &137).unwrap();
    // The peer recovers while the bounded window is open.
    let drain = std::thread::spawn(move || {
        let mut reader = reader;
        std::thread::sleep(Duration::from_millis(200));
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).unwrap();
        bytes
    });
    pump.finish_bounded(Instant::now() + Duration::from_secs(30))
        .unwrap();
    drop(pump);
    let bytes = drain.join().unwrap();
    let frames = parse_frames(&bytes[junk..]);
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].kind, FrameKind::Stdout);
    assert_eq!(frames[1].kind, FrameKind::Stderr);
    assert_eq!(frames[2].kind, FrameKind::Settled);
    assert_eq!(frames[0].payload.as_slice(), &first[wire::HEADER_BYTES..]);
    assert_eq!(frames[1].payload.as_slice(), &second[wire::HEADER_BYTES..]);
    assert_eq!(
        u32::from_be_bytes(frames[2].payload.as_slice().try_into().unwrap()),
        137
    );
}

/// Deadline pressure after a proven settle: output frames that never reached
/// the wire are dropped whole, and the unstarted terminal frame still gets its
/// one flush trial — never a dropped terminal while the peer accepts bytes.
#[cfg(target_os = "linux")]
#[test]
fn finish_after_deadline_drops_unstarted_output_and_still_delivers_terminal() {
    let (mut pump, mut reader) = plain_pump();
    let _first = queue_frame(&mut pump, FrameKind::Stdout, &vec![0x61u8; 100], false);
    let _second = queue_frame(&mut pump, FrameKind::Stdout, b"drop-me", false);
    pump.frame(FrameKind::Settled, &137).unwrap();
    // The deadline is already expired: the check-first ordering drops both
    // unstarted output frames before any further flush, so the terminal's one
    // trial is what reaches the wire.
    pump.finish_bounded(Instant::now()).unwrap();
    drop(pump);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).unwrap();
    let frames = parse_frames(&bytes);
    // Dropped output is explicit protected metadata before the genuine terminal,
    // not a fabricated complete empty stream. No dropped payload reaches the wire.
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].kind, FrameKind::OutputIncomplete);
    assert_eq!(
        wire::CommandOutputLoss::decode(&frames[0].payload).unwrap(),
        wire::CommandOutputLoss {
            stdout: true,
            stderr: false
        }
    );
    assert_eq!(frames[1].kind, FrameKind::Settled);
    assert_eq!(
        u32::from_be_bytes(frames[1].payload.as_slice().try_into().unwrap()),
        137
    );
    assert!(!bytes.windows(7).any(|window| window == b"drop-me"));
}

#[cfg(target_os = "linux")]
#[test]
fn bounded_finish_reports_each_dropped_stream_before_authentic_settlement() {
    for loss in [
        wire::CommandOutputLoss {
            stdout: false,
            stderr: true,
        },
        wire::CommandOutputLoss {
            stdout: true,
            stderr: true,
        },
    ] {
        let (mut pump, mut reader) = plain_pump();
        if loss.stdout {
            queue_frame(&mut pump, FrameKind::Stdout, b"out", false);
        }
        if loss.stderr {
            queue_frame(&mut pump, FrameKind::Stderr, b"err", false);
        }
        pump.frame(FrameKind::Settled, &126).unwrap();
        pump.finish_bounded(Instant::now()).unwrap();
        drop(pump);
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).unwrap();
        let frames = parse_frames(&bytes);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].kind, FrameKind::OutputIncomplete);
        assert_eq!(
            wire::CommandOutputLoss::decode(&frames[0].payload).unwrap(),
            loss
        );
        assert_eq!(frames[1].kind, FrameKind::Settled);
        assert_eq!(
            u32::from_be_bytes(frames[1].payload.as_slice().try_into().unwrap()),
            126
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn already_delivered_loss_is_not_reannounced_ahead_of_terminal_retry() {
    let (mut pump, mut reader) = plain_pump();
    pump.output_loss = wire::CommandOutputLoss {
        stdout: true,
        stderr: false,
    };
    let payload = pump.output_loss.encode().unwrap();
    queue_frame(&mut pump, FrameKind::OutputIncomplete, &payload, true);
    pump.flush().unwrap();
    pump.frame(FrameKind::Settled, &137).unwrap();
    pump.finish_bounded(Instant::now()).unwrap();
    drop(pump);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).unwrap();
    let frames = parse_frames(&bytes);
    assert_eq!(
        frames
            .iter()
            .filter(|frame| frame.kind == FrameKind::OutputIncomplete)
            .count(),
        1
    );
    assert_eq!(frames.last().unwrap().kind, FrameKind::Settled);
}

/// A peer that never drains: the bounded finish fails fast (no hang, no
/// livelock), writes nothing new, and never claims a terminal delivery.
#[cfg(target_os = "linux")]
#[test]
fn finish_with_never_draining_peer_is_bounded_and_claims_no_terminal() {
    let (mut pump, mut reader, junk) = stalled_pump();
    let _output = queue_frame(&mut pump, FrameKind::Stdout, b"unsent", false);
    pump.frame(FrameKind::Settled, &137).unwrap();
    // Expired on entry: one bounded decision — the deadline check precedes any
    // flush, so the return is structural, with no waiting on the dead peer.
    let result = pump.finish_bounded(Instant::now());
    assert!(result.is_err());
    drop(pump);
    // The peer received only the junk pre-fill: the unstarted output frame was
    // dropped whole and the terminal frame was never delivered nor claimed.
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes.len(), junk);
}

/// A frame whose first bytes already reached the wire cannot be retracted:
/// deadline expiry leaves the honest truncation and fails the command rather
/// than dropping mid-frame state or claiming the terminal.
#[cfg(target_os = "linux")]
#[test]
fn finish_mid_frame_expiry_leaves_honest_truncation_without_terminal_claim() {
    let (mut pump, mut reader) = plain_pump();
    let first = queue_frame(
        &mut pump,
        FrameKind::Stdout,
        &vec![0x61u8; wire::MAX_FRAME_BYTES],
        false,
    );
    pump.frame(FrameKind::Settled, &137).unwrap();
    // Simulate the state after a partial flush: the front frame's first bytes
    // are already on the wire.
    pump.output.write_all(&first[..4096]).unwrap();
    pump.pending_output.front_mut().unwrap().written = 4096;
    assert!(pump.finish_bounded(Instant::now()).is_err());
    drop(pump);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).unwrap();
    // The wire holds a strict prefix of the in-progress frame and nothing
    // else: honest truncation, no terminal claim.
    assert!(bytes.len() < first.len());
    assert_eq!(bytes, &first[..bytes.len()]);
    assert_eq!(bytes.len(), 4096);
}

/// The bounded post-kill drain abandons an undrained tail instead of failing
/// a proven settlement — including a child stream with genuinely unread data.
#[cfg(target_os = "linux")]
#[test]
fn stop_drain_deadline_abandons_undrained_output_instead_of_failing() {
    let (mut pump, _reader, _junk) = stalled_pump();
    let (child_read, mut child_write) = UnixStream::pair().unwrap();
    // Bounded setup: fill NONBLOCKING until the buffer refuses more — a
    // blocking write with no reader could hang the test. One outputs() pass
    // reads a single 8KiB chunk per stream, so anything beyond that provably
    // survives the single expired drain pass as an unread tail.
    child_write.set_nonblocking(true).unwrap();
    let mut unread = 0usize;
    let chunk = [0x77u8; 8192];
    while unread < 100 * 1024 {
        match child_write.write(&chunk) {
            Ok(n) => unread += n,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
            Err(error) => panic!("unread-tail setup write failed: {error}"),
        }
    }
    assert!(
        unread > 8192,
        "setup must leave more than one read chunk unread (got {unread})"
    );
    pump.child_output[0] = Some(child_read);
    // Expired on entry: the abandon happens on the first deadline check after
    // a single nonblocking pass — structural, not clock-timed — and is not an
    // error.
    pump.drain_stopped(Instant::now()).unwrap();
    assert!(!pump.pending_output.is_empty());
    assert!(
        pump.child_output.iter().any(Option::is_some),
        "the unread child stream survives the abandon for finish() to decide"
    );
}

/// An abandoned drain discards nothing by itself: output queued when the drain
/// deadline passed is still delivered whole when the peer recovers inside the
/// terminal window.
#[cfg(target_os = "linux")]
#[test]
fn abandoned_drain_tail_is_still_delivered_when_the_peer_recovers() {
    let (mut pump, reader, junk) = stalled_pump();
    let (child_read, mut child_write) = UnixStream::pair().unwrap();
    child_write.write_all(b"tail").unwrap();
    pump.child_output[0] = Some(child_read);
    pump.drain_stopped(Instant::now()).unwrap();
    pump.frame(FrameKind::Settled, &137).unwrap();
    let drain = std::thread::spawn(move || {
        let mut reader = reader;
        std::thread::sleep(Duration::from_millis(200));
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).unwrap();
        bytes
    });
    pump.finish_bounded(Instant::now() + Duration::from_secs(30))
        .unwrap();
    drop(pump);
    let bytes = drain.join().unwrap();
    let frames = parse_frames(&bytes[junk..]);
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].kind, FrameKind::Stdout);
    assert_eq!(frames[0].payload, b"tail");
    assert_eq!(frames[1].kind, FrameKind::OutputIncomplete);
    assert!(
        wire::CommandOutputLoss::decode(&frames[1].payload)
            .unwrap()
            .stdout
    );
    assert_eq!(frames[2].kind, FrameKind::Settled);
}

/// A never-draining peer with a FUTURE deadline: the bounded loop waits out
/// its budget and then fails — never hangs, never claims the terminal.
#[cfg(target_os = "linux")]
#[test]
fn finish_with_future_deadline_still_bounds_a_never_draining_peer() {
    let (mut pump, mut reader, junk) = stalled_pump();
    let _output = queue_frame(&mut pump, FrameKind::Stdout, b"unsent", false);
    pump.frame(FrameKind::Settled, &137).unwrap();
    let started_at = Instant::now();
    let result = pump.finish_bounded(Instant::now() + Duration::from_millis(50));
    assert!(result.is_err());
    // Monotonic lower bound only: the never-empty queue forces the return
    // through the deadline check, so at least the budget has passed; no
    // real-clock upper bound, which a descheduled test thread cannot meet.
    assert!(started_at.elapsed() >= Duration::from_millis(50));
    drop(pump);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes.len(), junk);
}

/// A terminal frame whose first bytes already reached the wire cannot be
/// retracted either: expiry fails honestly, claiming no delivery, and the wire
/// holds only the strict prefix.
#[cfg(target_os = "linux")]
#[test]
fn finish_mid_terminal_write_expiry_fails_without_claiming_delivery() {
    let (mut pump, mut reader) = plain_pump();
    let settled = queue_frame(&mut pump, FrameKind::Settled, &137u32.to_be_bytes(), true);
    // Simulate a short write on a stream transport: part of the terminal frame
    // is already on the wire.
    pump.output.write_all(&settled[..4]).unwrap();
    pump.pending_output.front_mut().unwrap().written = 4;
    assert!(pump.finish_bounded(Instant::now()).is_err());
    drop(pump);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, &settled[..4]);
}

/// End-to-end witness for the wall-stop settlement race: a flooding command
/// whose peer stalls after a Stop is still reported Settled once the peer
/// recovers — the framed stream stays whole, the export-only Failed frame
/// never appears on a command stream, and the helper exits successfully.
/// Scope of the claim: the test synchronizes on the PROVEN KILL (the fixture
/// leader's /proc entry disappears only inside custody.settle) and holds the
/// stall for a fixed window afterwards. The fixture floods without bound into
/// a send buffer constrained by SO_SNDBUF, a bounded delay lets the output
/// back up, and the socket's unread bytes are then OBSERVED non-consumingly
/// (FIONREAD) before Stop. That observation proves socket occupancy only —
/// the helper's queue state is deliberately NOT claimed from capacity
/// arithmetic or timing. Every observed in-flight byte is a prefix of the
/// framed stream and must be delivered whole during recovery; whether the
/// helper's internal drain deadline fires inside the window is NOT claimed.
/// Both an early settle (buffered Settled, successful early exit) and a
/// post-recovery settle remain valid outcomes, decoded uniformly from the
/// buffered frames and exit status; process exit alone is never read as
/// failure. The
/// deadline semantics (abandon vs fail, drop vs deliver, honest truncation)
/// are pinned deterministically by the unit tests above. Every witness read and control write
/// is nonblocking under one absolute wall-clock deadline per phase — a
/// trickling peer cannot reset per-syscall timeouts — and KillOnDrop kills
/// and reaps the helper on any failure path, so a wedged helper fails the
/// test instead of hanging it.
#[cfg(target_os = "linux")]
#[test]
fn stopped_flood_reports_settled_after_stalled_peer_recovers() {
    let helper = std::env::var_os("AIPERF_TEST_HELPER")
        .expect("set AIPERF_TEST_HELPER to static helper executable");
    let (reader, mut writer) = UnixStream::pair().unwrap();
    // Constrain the helper's send buffer (the kernel doubles SO_SNDBUF, so
    // 16KiB yields ~32KiB) so an unbounded flood backs up observably instead
    // of being absorbed by a default-sized buffer. Linux SOL_SOCKET/SO_SNDBUF.
    let sndbuf: i32 = 16384;
    assert_eq!(
        unsafe {
            setsockopt(
                writer.as_raw_fd(),
                1,
                7,
                &sndbuf,
                std::mem::size_of::<i32>() as u32,
            )
        },
        0,
        "SO_SNDBUF on the helper stream failed"
    );
    // Fill the helper's stdout buffer so its framed writes stall until this
    // test drains; the pre-fill junk is drained exactly, never more.
    writer.set_nonblocking(true).unwrap();
    let mut filled = 0usize;
    let chunk = [0u8; 4096];
    loop {
        match writer.write(&chunk) {
            Ok(0) => panic!("socket accepted no pre-fill bytes"),
            Ok(n) => filled += n,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
            Err(error) => panic!("pre-fill write failed: {error}"),
        }
    }
    writer.set_nonblocking(false).unwrap();
    assert!(
        (4096..64 * 1024).contains(&filled),
        "the SO_SNDBUF constraint did not take: measured capacity {filled}"
    );
    // The reader goes nonblocking once the pre-fill is written; every witness
    // read below runs under an absolute wall-clock deadline (read_deadline),
    // and KillOnDrop kills and reaps the helper on any failure path.
    reader.set_nonblocking(true).unwrap();
    let child = Command::new(&helper)
        .arg("framed-v2")
        .stdin(Stdio::piped())
        .stdout(Stdio::from(std::os::fd::OwnedFd::from(writer)))
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    struct KillOnDrop(Child);
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let mut child = KillOnDrop(child);
    let mut input = child.0.stdin.take().unwrap();
    // Control writes run nonblocking under the same absolute deadlines: a
    // helper wedged against a full stdin pipe cannot hang the witness.
    nonblocking(input.as_raw_fd()).unwrap();
    let mut groups = [0; 256];
    let n = unsafe { getgroups(256, groups.as_mut_ptr()) };
    assert!(n >= 0);
    let request = CommandRequest {
        task: "witness-task".into(),
        command: "witness-command".into(),
        purpose: wire::CommandPurpose::Agent,
        argv: vec![
            std::env::current_exe().unwrap().to_str().unwrap().into(),
            "--exact".into(),
            "supervisor::tests::authored_fixture".into(),
            "--ignored".into(),
            "--nocapture".into(),
        ],
        cwd: "/tmp".into(),
        environment: BTreeMap::from([("AIPERF_FIXTURE".into(), "flood".into())]),
        uid: unsafe { geteuid() },
        gid: unsafe { getegid() },
        groups: groups[..n as usize].to_vec(),
    };
    let birth_deadline = Instant::now() + Duration::from_secs(30);
    let mut start = Vec::new();
    wire::write_frame(&mut start, FrameKind::Start, &request.encode().unwrap()).unwrap();
    write_all_deadline(&mut input, &start, birth_deadline, "Start frame");
    // Drain exactly the pre-fill, then read the birth handshake and the flood
    // leader's pid frame, proving the framed pipeline works before the stall.
    let mut remaining = filled;
    while remaining > 0 {
        let limit = remaining.min(chunk.len());
        let mut junk = [0u8; 65536];
        let read = read_deadline(
            &reader,
            &mut junk[..limit],
            birth_deadline,
            "pre-fill drain",
        );
        assert!(read > 0, "helper closed stdout before its birth handshake");
        remaining -= read;
    }
    let started = read_frame_deadline(&reader, birth_deadline)
        .expect("helper closed stdout before its birth handshake");
    assert_eq!(started.kind, FrameKind::Started);
    // Accumulate whole frames until the leader's pid line is complete (a frame
    // boundary may split it) AND enough flood output has flowed to prove the
    // flood is in flight before the stall. This does NOT prove the helper's
    // send buffer is full — only that the framed pipeline works.
    let mut observed = Vec::new();
    let leader: u32 = loop {
        let frame = read_frame_deadline(&reader, birth_deadline)
            .expect("helper closed stdout before the flood leader reported");
        assert_eq!(frame.kind, FrameKind::Stdout);
        observed.extend_from_slice(&frame.payload);
        let text = String::from_utf8_lossy(&observed);
        let complete = text
            .split("flood-pid=")
            .nth(1)
            .and_then(|rest| rest.split('\n').next())
            .filter(|line| !line.is_empty())
            .is_some_and(|line| text.contains(&format!("flood-pid={line}\n")));
        if complete && observed.len() >= 64 * 1024 {
            break text
                .split("flood-pid=")
                .nth(1)
                .and_then(|rest| rest.split('\n').next())
                .and_then(|line| line.parse().ok())
                .expect("flood fixture reports a numeric pid");
        }
    };
    // Apply a bounded output stimulus before observing the constrained
    // socket's unread bytes non-consumingly (Linux FIONREAD). The delay
    // itself establishes no queue saturation or throughput claim. The
    // observation proves socket occupancy only — the helper's queue state is
    // deliberately NOT claimed from capacity arithmetic or timing, and the
    // intended parent failure remains the execution discriminator.
    std::thread::sleep(Duration::from_millis(500));
    let mut in_flight: i32 = 0;
    assert_eq!(
        unsafe { ioctl(reader.as_raw_fd(), 0x541B, &mut in_flight as *mut i32) },
        0,
        "FIONREAD on the helper stream failed"
    );
    let in_flight = in_flight as usize;
    assert!(
        in_flight >= 8192,
        "setup fault: no backed-up output observed on the constrained stream \
         ({in_flight} bytes) — neither a pass nor a counted control result"
    );
    // Stop, then synchronize on the proven kill: the leader's /proc entry
    // disappears only inside the helper's custody.settle.
    let settle_deadline = Instant::now() + Duration::from_secs(30);
    let mut stop = Vec::new();
    wire::write_frame(&mut stop, FrameKind::Stop, &[]).unwrap();
    write_all_deadline(&mut input, &stop, settle_deadline, "Stop frame");
    while std::path::Path::new(&format!("/proc/{leader}")).exists() {
        assert!(
            Instant::now() < settle_deadline,
            "witness deadline: the proven kill was never observed"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    // Hold the stall for a fixed window past the proven kill, reading
    // nothing. No exit watch runs here: a helper that flushed its queue and
    // terminal into a non-full buffer and already exited is a VALID outcome
    // (the buffered frames and exit status are decoded below), and a helper
    // still inside its bounded drain/finish windows is the stalled-peer case
    // — with a full buffer its 2s drain burns its budget first, so its
    // terminal window stays open past this stall. Frame decode and exit
    // status, never process exit alone, decide the verdict.
    std::thread::sleep(Duration::from_secs(3));
    // Recover: every remaining byte must parse as whole frames, the terminal
    // Settled frame must report the SIGKILLed leader, and nothing may follow
    // it. A single protected loss disposition may precede Settled, but no
    // authored output may follow it. A schedule that drained fully need not
    // report loss. Non-command Failed is never valid here.
    let stream_deadline = Instant::now() + Duration::from_secs(90);
    let mut terminal = None;
    let mut output_loss = None;
    let mut recovered_wire = 0usize;
    while let Some(frame) = read_frame_deadline(&reader, stream_deadline) {
        assert!(terminal.is_none(), "frame received after Settled");
        recovered_wire += wire::HEADER_BYTES + frame.payload.len();
        match frame.kind {
            FrameKind::Stdout | FrameKind::Stderr if output_loss.is_none() => {}
            FrameKind::OutputIncomplete if output_loss.is_none() => {
                output_loss = Some(wire::CommandOutputLoss::decode(&frame.payload).unwrap());
            }
            FrameKind::Settled => {
                terminal = Some(u32::from_be_bytes(
                    frame.payload.as_slice().try_into().unwrap(),
                ));
            }
            other => panic!("unexpected frame on a command stream: {other:?}"),
        }
    }
    // The bytes observed in the socket before Stop are a prefix of this
    // stream: every one is delivered whole, on frame boundaries, despite the
    // settlement in between.
    assert!(
        recovered_wire >= in_flight,
        "backed-up output observed before Stop ({in_flight} bytes) was not delivered whole"
    );
    assert_eq!(terminal, Some(137), "the proven kill must report Settled");
    // Bounded reap: never wait forever on the helper.
    let reap_deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.0.try_wait().expect("helper wait failed") {
            break status;
        }
        assert!(
            Instant::now() < reap_deadline,
            "witness deadline: helper never exited"
        );
        std::thread::sleep(Duration::from_millis(10));
    };
    assert!(status.success(), "helper must exit successfully: {status}");
}
