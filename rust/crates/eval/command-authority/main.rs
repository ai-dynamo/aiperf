// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Statically linked Linux authority: proof never executes task-controlled shell utilities.

mod operations;
mod supervisor;
#[allow(dead_code)]
#[path = "../src/model/wire/task/protocol.rs"]
mod task_protocol;

use std::{
    collections::BTreeSet,
    fs::File,
    io::{Read, Write},
    os::unix::process::CommandExt,
    process::Command,
    time::Duration,
};

unsafe extern "C" {
    fn fork() -> i32;
    fn dup2(old: i32, new: i32) -> i32;
    fn setsid() -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn kill(pid: i32, signal: i32) -> i32;
    fn prctl(option: i32, a: usize, b: usize, c: usize, d: usize) -> i32;
}

#[derive(Clone, Copy)]
struct Identity {
    pid: u32,
    start: u64,
    group: u32,
    session: u32,
    state: u8,
}

fn protect() -> Result<(), ()> {
    // Linux PR_SET_DUMPABLE and PR_SET_NO_NEW_PRIVS. No task receives a writable proof FD.
    // SAFETY: scalar Linux prctl arguments; both calls have no pointers.
    if unsafe { prctl(4, 0, 0, 0, 0) } != 0 || unsafe { prctl(38, 1, 0, 0, 0) } != 0 {
        return Err(());
    }
    Ok(())
}

/// Dumpability-only hardening applied before ANY input is read: a same-UID
/// peer without CAP_SYS_PTRACE must never open this process's descriptors or
/// memory through /proc, including while the first frame's kind is still
/// unread. Forked authored children inherit the non-dumpable flag and restore
/// it once the trusted descriptors are closed (restoring to 1 needs no
/// privilege), so authored parity is preserved; NO_NEW_PRIVS is one-way and
/// therefore stays post-fork for Start and pre-payload for no-child
/// operations.
fn protect_dumpable() -> Result<(), ()> {
    // SAFETY: scalar Linux prctl(PR_SET_DUMPABLE, 0); no pointers.
    if unsafe { prctl(4, 0, 0, 0, 0) } != 0 {
        return Err(());
    }
    Ok(())
}

/// Restore the authored-visible dumpable default in a forked child whose
/// trusted descriptors are already closed or replaced. Parent hardening must
/// not leak into the authored process's ptrace/core-dump behavior.
fn restore_dumpable() -> Result<(), ()> {
    // SAFETY: scalar Linux prctl(PR_SET_DUMPABLE, 1); no pointers.
    if unsafe { prctl(4, 1, 0, 0, 0) } != 0 {
        return Err(());
    }
    Ok(())
}

/// Linux ESRCH from the `/proc/<pid>/stat` paths: procfs looks the task up
/// again at open and at read time, and either lookup fails with ESRCH when the
/// process was reaped after the scan's readdir (both observed under ordinary
/// churn). Both helper targets (x86_64, aarch64) share the stable asm-generic
/// errno ABI, where ESRCH is 3.
const ESRCH: i32 = 3;

/// Whether an open/read failure on one `/proc/<pid>/stat` entry means the
/// process vanished mid-scan: ENOENT (the entry is gone) or ESRCH (the task
/// lookup failed). A vanished process cannot be a live match, so the scan
/// skips the entry instead of aborting.
fn is_vanish(error: &std::io::Error) -> bool {
    error.kind() == std::io::ErrorKind::NotFound || error.raw_os_error() == Some(ESRCH)
}

fn identity(pid: u32) -> Result<Option<Identity>, ()> {
    open_identity(pid, File::open(format!("/proc/{pid}/stat")))
}

/// Classifies the open of one `/proc/<pid>/stat` entry through the vanish
/// table: ENOENT (the entry is gone) or ESRCH (the task lookup failed at open)
/// skips the entry; anything else fails closed.
fn open_identity(pid: u32, opened: std::io::Result<impl Read>) -> Result<Option<Identity>, ()> {
    match opened {
        Ok(file) => read_identity(pid, file),
        Err(error) if is_vanish(&error) => Ok(None),
        Err(_) => Err(()),
    }
}

/// Reads and parses one `/proc/<pid>/stat` entry. A process that vanishes
/// mid-scan cannot be a live match, so the scan skips the entry and stays
/// bounded over the surviving entries: the open or read can fail with
/// ENOENT/ESRCH, and a task released between `do_task_stat`'s state read and
/// its `lock_task_sighand` block emits the complete record with the kernel's
/// `0/-1/-1` defaults, which cannot parse as a live identity. Every other
/// read or parse failure stays fail-closed.
fn read_identity(pid: u32, file: impl Read) -> Result<Option<Identity>, ()> {
    let mut bytes = Vec::new();
    match file.take(4097).read_to_end(&mut bytes) {
        Ok(_) => {}
        Err(error) if is_vanish(&error) => return Ok(None),
        Err(_) => return Err(()),
    }
    if bytes.len() > 4096 {
        return Err(());
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| ())?;
    let (_, rest) = text.rsplit_once(") ").ok_or(())?;
    let fields = rest.split_ascii_whitespace().collect::<Vec<_>>();
    let parsed = || {
        if fields.len() < 20 || fields[0].len() != 1 {
            return None;
        }
        Some(Identity {
            pid,
            state: fields[0].as_bytes()[0],
            group: fields[2].parse().ok()?,
            session: fields[3].parse().ok()?,
            start: fields[19].parse().ok()?,
        })
    };
    match parsed() {
        Some(item) => Ok(Some(item)),
        // do_task_stat (fs/proc/array.c) defaults ppid/pgrp/session to 0/-1/-1,
        // samples the state letter BEFORE the lock_task_sighand block that
        // would overwrite the defaults, so a task released between the two
        // emits the complete record with the 0/-1/-1 sentinel under ANY state
        // letter (observed: X, R, Z, D, S — killed group members report R
        // inside do_exit). The -1 fields appear only when that lock failed
        // (sighand == NULL after __exit_signal), a state no live task reaches;
        // a namespace-invisible id reads 0, never -1, and the fields sit after
        // the last ") " so a hostile comm cannot forge them. The sampled task
        // is released, but non-leader exec can transfer its pid/start to a
        // live worker during this read. Skipping that stat is a residual
        // sampling risk, separate from the status consult.
        // A dead record whose sighand lock held parses as before.
        None if fields.get(1..4) == Some(&["0", "-1", "-1"][..]) => Ok(None),
        None => Err(()),
    }
}

fn proc_status(pid: u32) -> std::io::Result<File> {
    File::open(format!("/proc/{pid}/status"))
}

/// Whether a Z/X-state scan entry still has live threads. A group leader whose
/// main thread exits (SYS_exit) while other threads keep running reports `Z`
/// in `/proc/<pid>/stat` with `Threads: 2` (or more) in `/proc/<pid>/status`:
/// the leader's zombie stays unreapable while its thread group survives (the
/// delay_group_leader check at reap time), so the state letter alone cannot
/// distinguish "dead leader, live group" from an ordinary dead process. The
/// distinction decides the termination proof: a task that setsid()s out of the
/// recorded group is unreachable by kill(-pgid), and counting its Z entry as
/// dead while its worker threads run would report a clean terminate over
/// surviving authored threads. The same status read also consults
/// `State:`: a non-Z/X state is alive even with `Threads: 1`, covering an old
/// zombie leader's stat followed by its execing worker's live status.
/// A dead status is confirmed by reopening the path: the source-inferred
/// explanation for the observed Z/X, Threads: 0 shape is that one status show
/// retains the released old leader across the tid exchange while the same
/// pid/start now belongs to the live execing worker. Either live observation
/// counts alive. Two dead/vanished observations count dead; any other failure
/// fails closed. These bounded reads are still not atomic. The opener seam
/// pins the confirmation itself, including its bounded opens, rather than a
/// bypassable boolean wrapper.
fn zombie_group_is_alive<R: Read>(
    mut open_status: impl FnMut() -> std::io::Result<R>,
) -> Result<bool, ()> {
    Ok(open_threads(open_status())? || open_threads(open_status())?)
}

/// Classifies the open of one `/proc/<pid>/status` entry through the vanish
/// table, exactly as the stat open does: ENOENT/ESRCH means the process is
/// gone (dead for this consult); anything else fails closed.
fn open_threads(opened: std::io::Result<impl Read>) -> Result<bool, ()> {
    match opened {
        Ok(file) => read_threads(file),
        Err(error) if is_vanish(&error) => Ok(false),
        Err(_) => Err(()),
    }
}

/// Reads `State:` and `Threads:` from one `/proc/<pid>/status` entry. The read
/// is bounded at 1 MiB: `Groups:` precedes `Threads:` and a task with
/// CAP_SETGID can inflate it toward NGROUPS_MAX (about 700 KiB with 10-digit
/// gids), so a bound sized only for plain records was reachable by
/// task-influenced content; past the bound the entry refuses rather than
/// guesses. A missing line, a non-numeric value, or non-UTF-8 bytes refuse
/// likewise. Zero is not an impossible value: `task_sig` (fs/proc/array.c)
/// prints 0 when `lock_task_sighand` fails after `__exit_signal` — the task
/// is being released, the same reap-race family as the stat sentinel. A
/// steady-state leader whose thread group still lives cannot be released
/// (delay_group_leader at reap time). Across exec's tid exchange, though, a
/// status show can retain the old leader task while the new leader lives
/// under the same pid/start (source-inferred, not instrumented on the host).
/// A Z/X zero is a dead observation, not a group-death guarantee; the caller
/// confirms it with a fresh open.
/// More than one thread OR a non-Z/X State is a surviving group: State covers
/// the old-Z-stat/new-live-status non-leader exec shape at both callers.
/// Fields within status are still sampled separately; this is not an atomic
/// liveness snapshot.
fn read_threads(file: impl Read) -> Result<bool, ()> {
    let mut bytes = Vec::new();
    match file.take(1_048_577).read_to_end(&mut bytes) {
        Ok(_) => {}
        Err(error) if is_vanish(&error) => return Ok(false),
        Err(_) => return Err(()),
    }
    if bytes.len() > 1_048_576 {
        return Err(());
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| ())?;
    let Some(line) = text.lines().find(|line| line.starts_with("Threads:")) else {
        return Err(());
    };
    let threads = line["Threads:".len()..]
        .trim()
        .parse::<u32>()
        .map_err(|_| ())?;
    let state = text
        .lines()
        .find(|line| line.starts_with("State:"))
        .and_then(|line| line["State:".len()..].split_ascii_whitespace().next())
        .filter(|state| state.len() == 1)
        .ok_or(())?;
    Ok(!matches!(state.as_bytes()[0], b'Z' | b'X') || threads > 1)
}

/// Whether a scanned entry enters the baseline and counts toward the
/// recording bound. A Z/X entry counts only while its thread group survives
/// — the same `State:`/`Threads:` consult as the terminate aliveness rule.
/// Docker init reaps adopted orphans, but a live parent can retain zombies
/// whose thread group is gone. Those entries can never become live matches:
/// a reaped pid recycles with a new start time. Excluding them admits no
/// survivor into the proof and keeps retained dead entries from tripping
/// the recording bound.
/// An execing worker's live status keeps the old leader's Z/X stat
/// counted; residual transitions within status are noted above.
/// The consult's fail-closed errors fail the scan.
fn scan_entry_is_live<R: Read>(
    item: &Identity,
    mut open_status: impl FnMut(u32) -> std::io::Result<R>,
) -> Result<bool, ()> {
    if matches!(item.state, b'Z' | b'X') {
        return zombie_group_is_alive(|| open_status(item.pid));
    }
    Ok(true)
}

/// Records observed-live /proc identities, sorted by pid. The bound is
/// 4096 counted-live entries; past it the scan refuses rather than truncating
/// the proof. It caps result memory and the framed baseline identity count,
/// not total reads: dead-group zombies cost one stat and two status reads but do
/// not count, so scan work scales with the namespace population. Launch is
/// bounded by the command deadline and terminate by the host's 3 s exec limit;
/// overrun fails toward uncertainty. Genuinely dead-group zombies cannot
/// become live matches until reaped and replaced by a new identity, but the
/// liveness observations are not atomic, as noted above.
fn scan() -> Result<Vec<Identity>, ()> {
    let mut result = Vec::new();
    for entry in std::fs::read_dir("/proc").map_err(|_| ())? {
        let name = entry.map_err(|_| ())?.file_name();
        let Some(name) = name.to_str() else { continue };
        let Ok(pid) = name.parse::<u32>() else {
            continue;
        };
        if let Some(item) = identity(pid)?
            && scan_entry_is_live(&item, proc_status)?
        {
            result.push(item);
            if result.len() > 4096 {
                return Err(());
            }
        }
    }
    result.sort_unstable_by_key(|item| item.pid);
    Ok(result)
}

fn launch(command: &str) -> Result<i32, ()> {
    launch_supervised(|| {
        // Only authored code uses the task shell. Proof launch/termination never uses its loader.
        let _ = Command::new("/bin/sh").args(["-lc", command]).exec();
    })
}

/// Direct-argv launch for callers whose argv is itself the execution contract
/// (for example a pinned `/bin/bash -c` readiness probe): the recorded child
/// execs the argv exactly and no task shell interprets it. Supervision,
/// framing, and the group-termination proof are identical to `launch`.
fn launch_argv(argv: &[String]) -> Result<i32, ()> {
    let Some((program, arguments)) = argv.split_first() else {
        return Err(());
    };
    launch_supervised(|| {
        let _ = Command::new(program).args(arguments).exec();
    })
}

/// Whether a gate failure means the gated child is gone. Each direction
/// carries its own proof. EPIPE on the release WRITE is reachable only once
/// the child's gate endpoint has closed, and a gated child closes that
/// endpoint only by dying — a successful exec closes it AFTER the release
/// byte is read, and a returned exec writes "F" first. ECONNRESET on the gate
/// READ is the same event one queue-state later: the parent writes only the
/// release byte, so a reset proves the child died with that byte still unread
/// in its receive queue — a child that consumed the byte and then failed exec
/// wrote "F", which is delivered as data, never as a reset. Every other
/// failure keeps the authority-failure result.
fn gate_peer_is_gone(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
    )
}

fn launch_supervised(exec: impl FnOnce()) -> Result<i32, ()> {
    use std::os::{fd::AsRawFd, unix::net::UnixStream};
    // Snapshot before fork: no authored descendant can be admitted into its own baseline.
    let baseline = scan()?;
    let (mut parent_gate, mut child_gate) = UnixStream::pair().map_err(|_| ())?;
    let (mut parent_output, child_output) = UnixStream::pair().map_err(|_| ())?;
    // SAFETY: this helper is single-threaded; the child owns its copied state and execs once.
    let pid = unsafe { fork() };
    if pid < 0 {
        return Err(());
    }
    if pid == 0 {
        drop(parent_gate);
        drop(parent_output);
        // The child never retains the protected outer Docker stdout endpoint. It cannot forge
        // header/completion records: authored bytes are length-framed by the protected parent.
        // SAFETY: both descriptors are live; dup2 atomically replaces only stdout in this child.
        if unsafe { dup2(child_output.as_raw_fd(), 1) } != 1 {
            return Err(());
        }
        drop(child_output);
        // SAFETY: setsid takes no arguments and creates this child's process group/session.
        if unsafe { setsid() } < 2 {
            return Err(());
        }
        // Trusted descriptors are closed or replaced above: restore the authored-visible
        // dumpable default so the parent's protected start does not leak into the task.
        restore_dumpable()?;
        child_gate.write_all(b"R").map_err(|_| ())?;
        let mut gate = [0];
        child_gate.read_exact(&mut gate).map_err(|_| ())?;
        if gate != *b"G" {
            return Err(());
        }
        // UnixStream descriptors are close-on-exec. Keep the gate until exec
        // succeeds; a returned exec failure must not become an authored exit.
        exec();
        let _ = child_gate.write_all(b"F");
        return Err(());
    }
    drop(child_gate);
    drop(child_output);
    let mut gate = [0];
    parent_gate.read_exact(&mut gate).map_err(|_| ())?;
    if gate != *b"R" {
        return Err(());
    }
    protect()?;
    let me = identity(pid as u32)?.ok_or(())?;
    if me.group != me.pid || me.session != me.pid || me.start == 0 {
        return Err(());
    }
    let mut header = format!("AIPERF-PGID-v1 {} {}", me.pid, me.start);
    for item in baseline.iter().chain(std::iter::once(&me)) {
        header.push_str(&format!(" {}:{}", item.pid, item.start));
    }
    if header.len() >= 65_536 {
        return Err(());
    }
    header.push('\n');
    let mut output = std::io::stdout().lock();
    output.write_all(header.as_bytes()).map_err(|_| ())?;
    output.flush().map_err(|_| ())?;
    // A gated child killed before it could read the release byte (a terminate
    // that landed in the header-to-release window) never execs and can never
    // report "F": its gate endpoint simply closed. The blocking read below
    // reports the same gone peer as the Ok(0) EOF an exec-close produces one
    // scheduling quantum later — or as ECONNRESET when the kill landed after
    // this write with the byte still unread in the child's queue. Only a
    // proven-gone peer takes that truthful reap-and-report path; any other
    // release-write failure stays an authority failure.
    if let Err(error) = parent_gate.write_all(b"G")
        && !gate_peer_is_gone(&error)
    {
        return Err(());
    }
    let exec_failed = loop {
        match parent_gate.read(&mut gate) {
            Ok(0) => break false,
            Ok(_) => break true,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            // The gone-peer classification covers this reset: the read side
            // can only observe it when the child died with the release byte
            // unread, which is the same dead-never-released event as the EOF.
            Err(error) if gate_peer_is_gone(&error) => break false,
            Err(_) => break true,
        }
    };
    drop(parent_gate);
    if exec_failed {
        let mut status = 0;
        loop {
            // SAFETY: reap only this helper's exact child after its exec failure.
            let waited = unsafe { waitpid(pid, &mut status, 0) };
            if waited == pid {
                break;
            }
            if waited < 0
                && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted
            {
                return Err(());
            }
        }
        return Err(());
    }
    let mut buffer = [0; 8192];
    loop {
        let count = parent_output.read(&mut buffer).map_err(|_| ())?;
        if count == 0 {
            break;
        }
        output.write_all(&[1]).map_err(|_| ())?;
        output
            .write_all(&(count as u32).to_le_bytes())
            .map_err(|_| ())?;
        output.write_all(&buffer[..count]).map_err(|_| ())?;
        // Payload must reach the host before a deadline, including short bytes without a newline.
        output.flush().map_err(|_| ())?;
    }
    let mut status = 0;
    loop {
        // SAFETY: status points to a live i32; pid is this helper's exact forked child.
        let waited = unsafe { waitpid(pid, &mut status, 0) };
        if waited == pid {
            break;
        }
        if waited < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return Err(());
        }
    }
    let code = if status & 0x7f == 0 {
        (status >> 8) & 0xff
    } else {
        128 + (status & 0x7f)
    };
    output.write_all(&[2]).map_err(|_| ())?;
    output.write_all(&4_u32.to_le_bytes()).map_err(|_| ())?;
    output.write_all(&code.to_le_bytes()).map_err(|_| ())?;
    output.flush().map_err(|_| ())?;
    Ok(0)
}

/// Whether one scanned entry survives the recorded group's termination: never
/// this helper itself, never a baseline member outside the recorded group, and
/// never a dead entry. Every other entry — a member of the recorded group that
/// kill(-pgid) did not reap, or a process that appeared after the baseline —
/// keeps the terminate loop from reporting clean. A Z/X letter alone does not
/// make an entry dead: a leader whose main thread exited while its threads
/// keep running reports Z with the group alive, so dead letters consult the
/// status State and thread count first; errors fail the
/// whole terminate() (exit 79). The feeding scan already excludes dead-group
/// zombies from its results; this consult stays so an entry whose
/// group died between the scan's consult and this one still counts as dead,
/// and so an entry counted live at scan time is re-decided fresh.
fn entry_is_alive<R: Read>(
    item: &Identity,
    group: u32,
    prior: &BTreeSet<(u32, u64)>,
    me: u32,
    mut open_status: impl FnMut(u32) -> std::io::Result<R>,
) -> Result<bool, ()> {
    if item.pid == me || (item.group != group && prior.contains(&(item.pid, item.start))) {
        return Ok(false);
    }
    if matches!(item.state, b'Z' | b'X') {
        return zombie_group_is_alive(|| open_status(item.pid));
    }
    Ok(true)
}

fn terminate_failure(stage: &'static str) {
    let _ = writeln!(std::io::stderr(), "authority terminate stage={stage}");
}

fn terminate(group: &str, start: &str, baseline: &str) -> Result<i32, ()> {
    let group = group
        .parse::<u32>()
        .map_err(|_| terminate_failure("validation"))?;
    let start = start
        .parse::<u64>()
        .map_err(|_| terminate_failure("validation"))?;
    if !(2..=i32::MAX as u32).contains(&group) || group == std::process::id() || start == 0 {
        terminate_failure("validation");
        return Err(());
    }
    let mut prior = BTreeSet::new();
    if baseline.len() > 65_536 {
        terminate_failure("validation");
        return Err(());
    }
    for field in baseline.split_ascii_whitespace() {
        let (pid, birth) = field
            .split_once(':')
            .ok_or_else(|| terminate_failure("validation"))?;
        let identity = (
            pid.parse::<u32>()
                .map_err(|_| terminate_failure("validation"))?,
            birth
                .parse::<u64>()
                .map_err(|_| terminate_failure("validation"))?,
        );
        if identity.0 == 0 || identity.1 == 0 || !prior.insert(identity) || prior.len() > 4097 {
            terminate_failure("validation");
            return Err(());
        }
    }
    if !prior.contains(&(group, start)) {
        terminate_failure("validation");
        return Err(());
    }
    if let Some(leader) = identity(group).map_err(|_| terminate_failure("identity-read"))?
        && (leader.start != start || leader.group != group)
    {
        terminate_failure("identity-mismatch");
        return Err(());
    }
    // SAFETY: validated positive group fits i32; negative PID signals only that recorded group.
    let _ = unsafe { kill(-(group as i32), 9) };
    let me = std::process::id();
    let mut clean = 0;
    let mut blocker = None;
    for scan_index in 0..100 {
        let mut alive = false;
        for item in &scan().map_err(|_| terminate_failure("scan"))? {
            if entry_is_alive(item, group, &prior, me, proc_status)
                .map_err(|_| terminate_failure("liveness"))?
            {
                blocker = Some((scan_index, *item, prior.contains(&(item.pid, item.start))));
                alive = true;
                break;
            }
        }
        clean = if alive { 0 } else { clean + 1 };
        if clean == 2 {
            return Ok(0);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    if let Some((scan_index, item, was_prior)) = blocker {
        let _ = writeln!(
            std::io::stderr(),
            "authority terminate stage=exhausted scans=100 clean={clean} blocker_scan={scan_index} pid={} start={} group={} state_byte={} prior={was_prior}",
            item.pid,
            item.start,
            item.group,
            item.state,
        );
    } else {
        terminate_failure("exhausted");
    }
    Err(())
}

fn run() -> Result<i32, ()> {
    // Close the /proc descriptor/memory window before any mode reads input: a
    // same-UID peer must not open the authority descriptors while the helper
    // is still waiting for its first frame or argv-driven input. Forked
    // authored children inherit the flag and restore it once the trusted
    // descriptors are closed (restoring to 1 needs no privilege), so task
    // parity is preserved; the one-way NO_NEW_PRIVS flag stays post-fork for
    // Start/launch and pre-payload for no-child operations.
    protect_dumpable().map_err(|_| {
        let _ = writeln!(std::io::stderr(), "authority stage=entry-protect");
    })?;
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    match arguments.as_slice() {
        [mode] if mode == "framed-v2" => match supervisor::run() {
            Ok(()) => Ok(0),
            Err(_) => {
                let _ = task_protocol::write_frame(
                    std::io::stdout(),
                    task_protocol::FrameKind::Failed,
                    &[],
                );
                Err(())
            }
        },
        [mode] if mode == "identity-v2" => {
            // Fixed response-only identity mode: full hardening BEFORE any
            // kernel query, passwd/home filesystem access, or output. The
            // one-way no-new-privs flag is safe here because this mode forks
            // no child and runs no authored command. Exactly one ResolvedUser
            // frame is emitted; no input is read.
            protect()?;
            let user = operations::current_identity().map_err(|_| ())?;
            task_protocol::write_frame(
                std::io::stdout(),
                task_protocol::FrameKind::Resolved,
                &user.encode().map_err(|_| ())?,
            )
            .map_err(|_| ())?;
            Ok(0)
        }
        [mode, destination, digest] if mode == "install-helper" => {
            // No-child authority operation: harden before task filesystem access.
            protect()?;
            operations::install_self(std::path::Path::new(destination), digest).map_err(|_| ())?;
            Ok(0)
        }
        [mode, arguments @ ..] if mode == "artifact-restore-v1" => {
            // No child utility or host extraction: consume the final view under
            // explicit task-root protections after applying no-child hardening.
            protect()?;
            operations::restore_artifact(arguments).map_err(|_| ())
        }
        [mode, command] if mode == "launch" => launch(command),
        [mode, argv @ ..] if mode == "launch-argv" => launch_argv(argv),
        [mode, group, start, baseline] if mode == "terminate" => {
            protect().map_err(|_| terminate_failure("protect"))?;
            terminate(group, start, baseline)
        }
        _ => Err(()),
    }
}

fn main() {
    // Diagnostics are content-free: neither authored commands nor captured credentials leak.
    std::process::exit(run().unwrap_or(79));
}

// The helper is built by the eval execution build script with plain rustc and no
// test harness; the eval-docker crate's `command_authority_source_unit_tests`
// driver compiles this same source with `rustc --test` and runs these pins. They are
// the deterministic form of the mid-scan vanish race: no host can schedule an
// ESRCH between a chosen open and read on demand, so the classification is
// pinned against synthesized readers instead. The zombie-leader consult
// is pinned against synthesized Threads: records plus a forked
// live shape: a real leader whose main thread exits while its worker runs.
// The baseline liveness rule (a zombie whose thread group is gone
// never enters the baseline and never counts toward the 4096-entry recording
// bound) is pinned per entry against a real unreaped child zombie and a
// forged-Z live entry, and through scan() itself.
#[cfg(test)]
mod tests {
    use super::*;

    fn live_group(pid: u32) -> Result<bool, ()> {
        zombie_group_is_alive(|| proc_status(pid))
    }

    fn proc_scan_entry_is_live(item: &Identity) -> Result<bool, ()> {
        scan_entry_is_live(item, proc_status)
    }

    fn proc_entry_is_alive(
        item: &Identity,
        group: u32,
        prior: &BTreeSet<(u32, u64)>,
        me: u32,
    ) -> Result<bool, ()> {
        entry_is_alive(item, group, prior, me, proc_status)
    }

    struct FailingRead(i32);

    impl Read for FailingRead {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::from_raw_os_error(self.0))
        }
    }

    #[test]
    fn open_arm_routes_through_the_vanish_classification() {
        // The open arm's use of is_vanish is pinned, not just the table: a
        // revert to a NotFound-only open arm fails the ESRCH assertion.
        // The Err constructors annotate the production Ok type (File).
        assert!(matches!(
            open_identity(42, Err::<File, _>(std::io::Error::from_raw_os_error(ESRCH))),
            Ok(None)
        ));
        assert!(matches!(
            open_identity(
                42,
                Err::<File, _>(std::io::Error::new(std::io::ErrorKind::NotFound, "gone"))
            ),
            Ok(None)
        ));
        // Any other open failure (here EPERM) fails closed.
        assert!(open_identity(42, Err::<File, _>(std::io::Error::from_raw_os_error(1))).is_err());
    }

    #[test]
    fn mid_scan_vanish_is_skipped_never_fatal() {
        // Reaped between open and read: ESRCH skips the entry.
        assert!(matches!(read_identity(42, FailingRead(ESRCH)), Ok(None)));
        // Released between do_task_stat's state read and its sighand lock: the
        // kernel emits the complete record with the 0/-1/-1 sentinel defaults
        // under ANY state letter, and the -1 fields cannot parse as u32. These
        // are exact probe-captured records (52 fields; X from the first final's
        // probe, R and Z from the second final's 30M-read probe), which also
        // pin the skip against a narrowing mutant keyed on `fields.len() < 20`
        // — it skips nothing here and fails these pins. Killed group members
        // report state R inside do_exit, which is why the key is the sentinel,
        // never the state letter.
        let dead_x = b"1692005 (true) X 0 -1 -1 0 -1 4227084 110 0 0 0 0 0 0 0 25 5 0 0 81823300 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 17 10 0 0 0 0 0 0 0 0 0 0 0 0 0\n";
        assert!(matches!(read_identity(1692005, &dead_x[..]), Ok(None)));
        let dead_r = b"3620644 (autoreap) R 0 -1 -1 0 -1 4227148 19 0 0 0 0 0 0 0 25 5 0 0 81934936 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 17 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n";
        assert!(matches!(read_identity(3620644, &dead_r[..]), Ok(None)));
        let dead_z = b"3467561 (waitreap) Z 0 -1 -1 0 -1 4227148 21 0 0 0 0 0 0 0 25 5 0 0 81934454 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 17 11 0 0 0 0 0 0 0 0 0 0 0 0 0\n";
        assert!(matches!(read_identity(3467561, &dead_z[..]), Ok(None)));
        // The sentinel skips regardless of the state letter: the letter is
        // sampled before the sighand lock, so none is exclusive to live tasks
        // (the second final's probe captured the sentinel with X, R, Z, D and
        // S), and the guard never reads it, so letter-agnosticism is
        // structural. The loop covers the observed letters plus the rest of
        // the current task_state_array forms (x = TASK_DEAD, K, W, N); a skip
        // restricted to the common states (mutant m1) fails this loop.
        let text = std::str::from_utf8(dead_r).unwrap();
        for state in [
            "R", "S", "D", "T", "t", "X", "Z", "x", "K", "W", "P", "I", "N",
        ] {
            let record = text.replacen(") R ", &format!(") {state} "), 1);
            assert!(
                matches!(read_identity(3620644, record.as_bytes()), Ok(None)),
                "state {state}"
            );
        }
        // Contrast: the sentinel is exact, so a non-sentinel unparseable field
        // fails closed even in the same record shape and state letter —
        // pgrp=-2, session=x, and the never-emitted ppid=1 with -1/-1 all
        // refuse the scan.
        for forged in [
            text.replacen(" 0 -1 -1 ", " 0 -2 -1 ", 1),
            text.replacen(" 0 -1 -1 ", " 0 -1 x ", 1),
            text.replacen(" 0 -1 -1 ", " 1 -1 -1 ", 1),
        ] {
            assert!(
                read_identity(3620644, forged.as_bytes()).is_err(),
                "{forged}"
            );
        }
        // A reaped child is already gone at open: NotFound skips it.
        let mut child = Command::new("/bin/true").spawn().unwrap();
        let reaped = child.id();
        child.wait().unwrap();
        assert!(matches!(identity(reaped), Ok(None)));
    }

    #[test]
    fn vanish_classification_is_exactly_enoent_or_esrch() {
        for error in [
            std::io::Error::from_raw_os_error(ESRCH),
            std::io::Error::from_raw_os_error(2),
            std::io::Error::new(std::io::ErrorKind::NotFound, "gone"),
        ] {
            assert!(is_vanish(&error), "{error:?}");
        }
        for error in [
            std::io::Error::from_raw_os_error(1),
            std::io::Error::from_raw_os_error(5),
            std::io::Error::other("unexpected"),
        ] {
            assert!(!is_vanish(&error), "{error:?}");
        }
    }

    #[test]
    fn other_read_failures_and_malformed_stats_stay_fail_closed() {
        // EPERM is not a vanish: an unreadable live process refuses the scan.
        assert!(read_identity(42, FailingRead(1)).is_err());
        // A zero-byte stat fails closed: procfs never emits one (a failing
        // proc_single_show errors the read with ESRCH instead; observed 0 in
        // 5.7M reads), so the impossible input refuses rather than skips.
        assert!(read_identity(42, &b""[..]).is_err());
        // Over the 4096-byte stat bound, non-UTF-8, and unparseable all refuse.
        assert!(read_identity(42, &vec![b'x'; 5000][..]).is_err());
        assert!(read_identity(42, &b"\xff\xfe"[..]).is_err());
        assert!(read_identity(42, &b"42 (sh) R 1 2"[..]).is_err());
    }

    #[test]
    fn live_stat_parses_its_identity() {
        // Fields after ") ": state ppid pgrp session ... starttime at index 19.
        let stat = b"42 (sh) R 1 42 42 0 -1 4194304 100 0 0 0 0 0 0 0 20 0 1 0 1234567 100 1";
        let item = read_identity(42, &stat[..]).unwrap().expect("live stat");
        assert_eq!(item.pid, 42);
        assert_eq!(item.state, b'R');
        assert_eq!(item.group, 42);
        assert_eq!(item.session, 42);
        assert_eq!(item.start, 1234567);
        // A comm containing ") " is split at its last occurrence, like procfs.
        let tricky = b"42 (a) b) c) S 1 7 9 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 99 100 1";
        let item = read_identity(42, &tricky[..])
            .unwrap()
            .expect("tricky comm");
        assert_eq!(
            (item.state, item.group, item.session, item.start),
            (b'S', 7, 9, 99)
        );
        // A complete state-X (dead) record whose sighand lock still held —
        // valid pgid/session — still parses and is recorded with its state,
        // exactly as before the mid-scan fix; terminate() applies its own
        // aliveness rule to X/Z letters (the thread-count consult).
        let dead = b"42 (true) X 0 42 42 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 99 100 1";
        let item = read_identity(42, &dead[..])
            .unwrap()
            .expect("complete dead record");
        assert_eq!((item.state, item.start), (b'X', 99));
    }

    #[test]
    fn identity_reads_a_live_process() {
        let me = identity(std::process::id())
            .unwrap()
            .expect("own /proc stat");
        assert_eq!(me.pid, std::process::id());
        assert!(me.start != 0);
    }

    #[test]
    fn scan_records_this_live_process_sorted_and_bounded() {
        match scan() {
            Ok(items) => {
                assert!(items.len() <= 4096);
                assert!(items.iter().any(|item| item.pid == std::process::id()));
                assert!(items.windows(2).all(|pair| pair[0].pid < pair[1].pid));
            }
            // A host outside the recording bounds fails closed there, not here.
            Err(()) => eprintln!(
                "host /proc is outside the helper's recording bounds; live scan pin not exercised"
            ),
        }
    }

    #[test]
    fn scan_liveness_rule_counts_only_surviving_groups() {
        // The rule pinned per entry, with no scale needed. A live
        // letter never consults the thread count: u32::MAX sits above
        // pid_max (at most 2^22), so a consult would read a vanished entry
        // and answer dead — a consult-on-every-letter mutant turns this pin
        // red.
        let live = Identity {
            pid: u32::MAX,
            start: 1,
            group: 9,
            session: 9,
            state: b'R',
        };
        assert_eq!(proc_scan_entry_is_live(&live), Ok(true));
        // A Z/X entry that vanished between the directory walk and the
        // consult is dead (the vanish classification), never counted.
        for state in [b'Z', b'X'] {
            let gone = Identity {
                pid: u32::MAX,
                start: 1,
                group: 9,
                session: 9,
                state,
            };
            assert_eq!(
                proc_scan_entry_is_live(&gone),
                Ok(false),
                "state {}",
                state as char
            );
        }
        // A real unreaped child (state Z, Threads: 1) is dead weight and
        // never counted: the exact steady-state shape a non-reaping PID 1
        // accumulates. A mutant whose consult always answers alive turns
        // this pin red.
        let mut child = Command::new("/bin/true").spawn().unwrap();
        let pid = child.id();
        let zombie = wait_for_state(pid, b'Z').expect("spawned child never reported Z");
        assert_eq!(proc_scan_entry_is_live(&zombie), Ok(false));
        child.wait().unwrap();
        // A Z letter over this live multithreaded harness entry stays
        // counted: its Threads: is above 1. A mutant that excludes every
        // Z/X letter without consulting turns this pin red (and would wedge
        // the terminate rule over surviving authored threads).
        let this = identity(std::process::id())
            .unwrap()
            .expect("own /proc identity");
        assert_eq!(
            live_group(this.pid),
            Ok(true),
            "test harness must be multithreaded for the forged-Z scan pin to discriminate"
        );
        let forged = Identity {
            pid: this.pid,
            start: this.start,
            group: 9,
            session: 9,
            state: b'Z',
        };
        assert_eq!(proc_scan_entry_is_live(&forged), Ok(true));
    }

    #[test]
    fn scan_excludes_dead_group_zombies_from_the_recording() {
        // The rule through scan() itself against a real zombie: the
        // unreaped child (state Z, Threads: 1) must not appear in the
        // result at all, while this live harness process must. A mutant
        // that records dead-group zombies again — the
        // unconditional push, including the halfway form that counts only
        // live entries toward the bound but still records the dead ones
        // (which would blow the framed header's byte bound instead) — turns
        // the first assertion red.
        let mut child = Command::new("/bin/true").spawn().unwrap();
        let zombie = child.id();
        let _ = wait_for_state(zombie, b'Z').expect("spawned child never reported Z");
        match scan() {
            Ok(items) => {
                assert!(
                    !items.iter().any(|item| item.pid == zombie),
                    "dead-group zombie recorded in the baseline"
                );
                assert!(items.iter().any(|item| item.pid == std::process::id()));
            }
            // A host outside the recording bounds fails closed there, not here.
            Err(()) => eprintln!(
                "host /proc is outside the helper's recording bounds; zombie-exclusion pin not exercised"
            ),
        }
        child.wait().unwrap();
    }

    #[test]
    fn non_leader_exec_keeps_a_zombie_stat_with_live_status_alive() {
        // de_thread preserves pid/start while replacing the zombie leader with
        // its execing worker. Stat can sample the old Z leader and status the
        // new single-threaded R leader: Threads: 1 alone falsely answers dead.
        let stat = b"42 (exec-loop) Z 1 42 42 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 99 100 1";
        let leader = read_identity(42, &stat[..]).unwrap().unwrap();
        assert_eq!((leader.state, leader.start), (b'Z', 99));
        for state in [
            "R (running)",
            "S (sleeping)",
            "D (disk sleep)",
            "T (stopped)",
        ] {
            let status = format!("Name:\texec-loop\nState:\t{state}\nPid:\t42\nThreads:\t1\n");
            assert_eq!(read_threads(status.as_bytes()), Ok(true), "{state}");
        }
        for state in ["Z (zombie)", "X (dead)"] {
            let status = format!("State:\t{state}\nThreads:\t1\n");
            assert_eq!(read_threads(status.as_bytes()), Ok(false), "{state}");
        }
        // Pin BOTH liveness functions through the shared status opener. A sleep
        // child is single-threaded and live; the forged Z/X stat represents
        // the old leader read, without relying on scheduling an exec window.
        let mut child = Command::new("/bin/sleep").arg("30").spawn().unwrap();
        let pid = child.id();
        let prior = BTreeSet::new();
        let results = [b'Z', b'X'].map(|state| {
            let old = Identity {
                pid,
                state,
                ..leader
            };
            (
                proc_scan_entry_is_live(&old),
                proc_entry_is_alive(&old, 5, &prior, std::process::id()),
            )
        });
        child.kill().unwrap();
        child.wait().unwrap();
        for (scan, terminate) in results {
            assert_eq!(scan, Ok(true), "baseline consult");
            assert_eq!(terminate, Ok(true), "terminate re-check");
        }
    }

    #[test]
    fn both_liveness_callers_confirm_a_released_exec_leader() {
        let item = Identity {
            pid: 42,
            start: 99,
            group: 42,
            session: 42,
            state: b'Z',
        };
        let prior = BTreeSet::new();
        for state in [b'Z', b'X'] {
            let item = Identity { state, ..item };
            for scan in [true, false] {
                let records = [
                    &b"State:\tZ (zombie)\nThreads:\t0\n"[..],
                    &b"State:\tR (running)\nThreads:\t1\n"[..],
                ];
                let mut opens = 0;
                let mut open_status = |pid| {
                    assert_eq!(pid, item.pid, "opener must consult the classified identity");
                    let record = records[opens];
                    opens += 1;
                    Ok(record)
                };
                let result = if scan {
                    scan_entry_is_live(&item, &mut open_status)
                } else {
                    entry_is_alive(&item, 7, &prior, 8, &mut open_status)
                };
                assert_eq!(result, Ok(true), "scan={scan} state={}", state as char);
                assert_eq!(opens, 2, "both callers must use fresh-open confirmation");
            }
        }
    }

    #[test]
    fn released_exec_leader_needs_a_fresh_dead_confirmation() {
        // First show retains the released old leader; the next open resolves
        // the execing worker under the SAME pid/start. One dead read is not proof.
        let old = &b"State:\tZ (zombie)\nThreads:\t0\n"[..];
        let live = &b"State:\tR (running)\nThreads:\t1\n"[..];
        let dead = &b"State:\tZ (zombie)\nThreads:\t1\n"[..];
        for (records, expected, count) in [
            ([old, live], true, 2),
            ([old, dead], false, 2),
            ([dead, dead], false, 2),
            ([live, dead], true, 1),
        ] {
            let mut calls = 0;
            assert_eq!(
                zombie_group_is_alive(|| {
                    let record = records[calls];
                    calls += 1;
                    Ok(record)
                }),
                Ok(expected)
            );
            assert_eq!(
                calls, count,
                "confirmation must be bounded and short-circuit live"
            );
        }
        let mut calls = 0;
        assert!(
            zombie_group_is_alive(|| {
                calls += 1;
                Err::<&[u8], _>(std::io::Error::from_raw_os_error(1))
            })
            .is_err()
        );
        assert_eq!(calls, 1, "never retry a fail-closed error");
        let mut calls = 0;
        assert!(
            zombie_group_is_alive(|| {
                calls += 1;
                if calls == 1 {
                    Ok(old)
                } else {
                    Err(std::io::Error::from_raw_os_error(1))
                }
            })
            .is_err()
        );
        assert_eq!(calls, 2);
        let mut calls = 0;
        assert_eq!(
            zombie_group_is_alive(|| {
                calls += 1;
                if calls == 1 {
                    Err(std::io::Error::from_raw_os_error(ESRCH))
                } else {
                    Ok(live)
                }
            }),
            Ok(true)
        );
        assert_eq!(calls, 2, "vanish still requires fresh confirmation");
        for error in [2, ESRCH] {
            let mut calls = 0;
            assert_eq!(
                zombie_group_is_alive(|| {
                    calls += 1;
                    Err::<File, _>(std::io::Error::from_raw_os_error(error))
                }),
                Ok(false)
            );
            assert_eq!(calls, 2, "two vanished opens confirm dead");
        }
    }

    #[test]
    fn status_threads_consult_is_exact() {
        // The distinction: a leader zombie with a surviving worker
        // reports Threads: 2 (alive); an ordinary unreaped zombie is alone in
        // its group at Threads: 1 (dead). A mutant whose consult always
        // answers dead fails the first pin; one that always answers alive
        // fails the second.
        let escaped = b"Name:\tshape\nUmask:\t0022\nState:\tZ (zombie)\nTgid:\t100\nNgid:\t0\nPid:\t100\nPPid:\t1\nThreads:\t2\n";
        assert_eq!(read_threads(&escaped[..]), Ok(true));
        let plain = b"Name:\ttrue\nState:\tZ (zombie)\nTgid:\t101\nNgid:\t0\nPid:\t101\nPPid:\t100\nThreads:\t1\n";
        assert_eq!(read_threads(&plain[..]), Ok(false));
        // A leader with several surviving workers is alive by the same rule.
        let crowd = b"Name:\tshape\nState:\tZ (zombie)\nTgid:\t102\nNgid:\t0\nPid:\t102\nPPid:\t1\nThreads:\t3\n";
        assert_eq!(read_threads(&crowd[..]), Ok(true));
        // Zero is the kernel's released-task record (task_sig prints 0 when
        // lock_task_sighand fails after __exit_signal): this is one dead
        // observation, not group-death proof. A mutant that reintroduces
        // the fail-closed zero turns these pins red. The second record is
        // a full released-task record as the kernel renders it
        // (State: X, PPid: 0, NS*: 0, SigQ: 0/0).
        assert_eq!(
            read_threads(&b"State:\tX (dead)\nThreads:\t0\n"[..]),
            Ok(false)
        );
        let released = b"Name:\tprobe2\nState:\tX (dead)\nTgid:\t250408\nNgid:\t0\nPid:\t250408\nPPid:\t0\nTracerPid:\t0\nUid:\t1000\t1000\t1000\t1000\nGid:\t1000\t1000\t1000\t1000\nFDSize:\t0\nGroups:\t962 1000 \nNStgid:\t0\nNSpid:\t0\nNSpgid:\t0\nNSsid:\t0\nKthread:\t0\nThreads:\t0\nSigQ:\t0/0\n";
        assert_eq!(read_threads(&released[..]), Ok(false));
        // A task with CAP_SETGID can inflate Groups: (which precedes
        // Threads:) toward NGROUPS_MAX; the bound must still resolve
        // Threads: past a task-influenced prefix.
        let mut inflated = b"Name:\tshape\nState:\tZ (zombie)\nGroups:\t".to_vec();
        inflated.extend_from_slice(&b"1000 "[..].repeat(40_000));
        inflated.extend_from_slice(b"\nThreads:\t2\n");
        assert_eq!(read_threads(&inflated[..]), Ok(true));
        // The lookup anchors on line starts: a hostile comm carrying the
        // text "Threads:1" (the kernel escapes newlines, so it cannot inject
        // a line) must not satisfy it — the real line decides. A substring
        // or split_once mutant turns this red.
        let forged_name = b"Name:\tThreads:1\nState:\tZ (zombie)\nThreads:\t2\n";
        assert_eq!(read_threads(&forged_name[..]), Ok(true));
        // A missing line, a non-numeric value, and non-UTF-8 bytes all fail
        // closed rather than guess.
        assert!(read_threads(&b"Name:\tshape\nState:\tZ (zombie)\n"[..]).is_err());
        assert!(read_threads(&b"State:\tR (running)\nThreads:\tmany\n"[..]).is_err());
        for malformed in [
            &b"Threads:\t1\n"[..],
            &b"State:\nThreads:\t1\n"[..],
            &b"State:\tZZ (zombie)\nThreads:\t1\n"[..],
            &b"Name:\tState:R\nThreads:\t1\n"[..],
        ] {
            assert!(read_threads(malformed).is_err(), "{malformed:?}");
        }
        assert!(read_threads(&b"\xff\xfe"[..]).is_err());
        // The bound itself is pinned, not just malformed input: a record
        // whose valid Threads: line sits past 1 MiB refuses — a 2 MiB-bound
        // or unbounded mutant would read it alive.
        let mut over = b"Name:\tshape\nState:\tZ (zombie)\nGroups:\t".to_vec();
        over.extend_from_slice(&b"1000 "[..].repeat(300_000));
        over.extend_from_slice(b"\nThreads:\t2\n");
        assert!(over.len() > 1_048_576);
        assert!(read_threads(&over[..]).is_err());
        // The read arm routes through the vanish table: an entry gone between
        // the scan and the consult is dead; any other read error refuses.
        assert_eq!(read_threads(FailingRead(ESRCH)), Ok(false));
        assert_eq!(read_threads(FailingRead(2)), Ok(false));
        assert!(read_threads(FailingRead(1)).is_err());
        // The open arm routes through the same vanish classification (pinned
        // against a NotFound-only mutant, as in the stat open arm).
        assert_eq!(
            open_threads(Err::<File, _>(std::io::Error::from_raw_os_error(ESRCH))),
            Ok(false)
        );
        assert_eq!(
            open_threads(Err::<File, _>(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "gone"
            ))),
            Ok(false)
        );
        assert!(open_threads(Err::<File, _>(std::io::Error::from_raw_os_error(1))).is_err());
    }

    #[test]
    fn aliveness_keeps_the_self_baseline_and_group_rules() {
        let me = std::process::id();
        let prior: BTreeSet<(u32, u64)> = [(424242, 9_999_999)].into_iter().collect();
        let item = |pid: u32, state: u8, group: u32, start: u64| Identity {
            pid,
            start,
            group,
            session: group,
            state,
        };
        // The helper never counts itself.
        assert_eq!(
            proc_entry_is_alive(&item(me, b'R', 5, 1), 5, &prior, me),
            Ok(false)
        );
        // A baseline member outside the recorded group is not a survivor, even
        // under a dead letter: the baseline rule runs before any state consult.
        assert_eq!(
            proc_entry_is_alive(&item(424242, b'R', 9, 9_999_999), 5, &prior, me),
            Ok(false)
        );
        assert_eq!(
            proc_entry_is_alive(&item(424242, b'Z', 9, 9_999_999), 5, &prior, me),
            Ok(false)
        );
        // A recycled start time on a baseline pid is a new process.
        assert_eq!(
            proc_entry_is_alive(&item(424242, b'R', 9, 9_999_998), 5, &prior, me),
            Ok(true)
        );
        // A baseline member inside the recorded group is a survivor.
        assert_eq!(
            proc_entry_is_alive(&item(424242, b'R', 5, 9_999_999), 5, &prior, me),
            Ok(true)
        );
        // A new live process outside the group blocks a clean report.
        assert_eq!(
            proc_entry_is_alive(&item(424243, b'S', 9, 1), 5, &prior, me),
            Ok(true)
        );
        // A Z/X entry that vanished between the scan and its status consult is
        // dead (the vanish classification), never a survivor. u32::MAX is above
        // pid_max (at most 2^22), so the consult's open always sees ENOENT
        // regardless of host pid occupancy or recycling.
        assert_eq!(
            proc_entry_is_alive(&item(u32::MAX, b'Z', 9, 1), 5, &prior, me),
            Ok(false)
        );
        assert_eq!(
            proc_entry_is_alive(&item(u32::MAX, b'X', 9, 1), 5, &prior, me),
            Ok(false)
        );
        // The baseline-before-consult ordering is pinned discriminatively, not
        // latently: this harness process is a live multithreaded /proc entry,
        // so as a baseline member outside the recorded group under a Z letter
        // the baseline rule answers dead without opening status, while a
        // consult-first mutant would read Threads: >= 2 and answer alive. The
        // multithread precondition is asserted, never assumed.
        let this = identity(std::process::id())
            .unwrap()
            .expect("own /proc identity");
        assert_eq!(
            live_group(this.pid),
            Ok(true),
            "test harness must be multithreaded for the ordering pin to discriminate"
        );
        let prior_self: BTreeSet<(u32, u64)> = [(this.pid, this.start)].into_iter().collect();
        assert_eq!(
            proc_entry_is_alive(
                &item(this.pid, b'Z', 9, this.start),
                5,
                &prior_self,
                this.pid.wrapping_add(1).max(2),
            ),
            Ok(false)
        );
    }

    /// Raw single-thread exit (SYS_exit, never exit_group): the calling thread
    /// exits while the rest of its thread group keeps running.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn exit_thread(code: i32) -> ! {
        unsafe {
            #[cfg(target_arch = "x86_64")]
            core::arch::asm!(
                "syscall",
                in("rax") 60_i64, // SYS_exit
                in("rdi") code,
                options(noreturn),
            );
            #[cfg(target_arch = "aarch64")]
            core::arch::asm!(
                "svc #0",
                in("x8") 93_u64, // SYS_exit
                in("x0") code,
                options(noreturn),
            );
        }
    }

    /// Clone of a worker thread plus its bounded loop and exit as ONE asm
    /// block: CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND |
    /// CLONE_THREAD (mask 0x1_0f00), so the worker shares the child's address
    /// space and thread group without any post-fork allocation. The worker
    /// (rax/x0 == 0 after the clone syscall) enters the block's closed
    /// nanosleep loop and leaves only through SYS_exit: it never executes
    /// compiled code and never returns through the bare static stack, by
    /// construction, whatever the compiler does with inlining, frame
    /// pointers, or register allocation. (A split clone/loop shape is unsafe
    /// exactly there: a non-inlined clone_worker ret pops past the static
    /// array into a neighboring static, the worker segfaults under signal
    /// teardown, and the consult reads the crash window's Threads: 2.) Only
    /// the forked leader falls out of the block
    /// with the worker's tid and runs compiled code, on its real stack.
    /// Returns the worker tid in the leader, or a negative errno. The x86_64
    /// arm is pinned on live hosts (disassembly, strace, the pin below); the
    /// aarch64 arm's instruction text is verified assembled-only — it
    /// assembles cleanly and has never executed on a host.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn clone_and_run_worker(stack_top: *mut u8) -> i64 {
        #[repr(C)]
        struct Timespec {
            sec: i64,
            nsec: i64,
        }
        static ONE_SECOND: Timespec = Timespec { sec: 1, nsec: 0 };
        let tid: i64;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::asm!(
                "syscall", // clone(flags, stack, 0, 0, 0)
                "test rax, rax",
                "jnz 3f", // leader: worker tid in rax
                // Worker: five seconds of one-second naps, then exit.
                // Registers only; the bare static stack is never touched.
                "mov r12, 5",
                "2:",
                "mov rax, 35", // SYS_nanosleep
                "lea rdi, [rip + {one}]",
                "xor esi, esi",
                "syscall",
                "dec r12",
                "jnz 2b",
                "mov rax, 60", // SYS_exit
                "xor edi, edi",
                "syscall",
                "3:",
                one = sym ONE_SECOND,
                inlateout("rax") 56_i64 => tid, // SYS_clone
                inlateout("rdi") 0x1_0f00_usize => _, // the mask above
                inlateout("rsi") stack_top => _,
                in("rdx") 0_usize,  // no CLONE_PARENT_SETTID
                in("r10") 0_usize,  // no CLONE_CHILD_SETTID
                in("r8") 0_usize,   // no CLONE_SETTLS
                out("rcx") _,
                out("r11") _,
                lateout("r12") _,
                options(nostack),
            );
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!(
                "svc #0", // clone(flags, stack, 0, 0, 0)
                "cbnz x0, 3f", // leader: worker tid in x0
                // Worker: five seconds of one-second naps, then exit.
                // Registers only; the bare static stack is never touched.
                "mov x9, #5",
                "2:",
                "adrp x0, {one}",
                "add x0, x0, :lo12:{one}",
                "mov x1, xzr",
                "mov x8, #101", // SYS_nanosleep
                "svc #0",
                "sub x9, x9, #1",
                "cbnz x9, 2b",
                "mov x8, #93", // SYS_exit
                "mov x0, xzr",
                "svc #0",
                "3:",
                one = sym ONE_SECOND,
                inlateout("x0") 0x1_0f00_usize => tid,
                inlateout("x1") stack_top => _,
                in("x2") 0_usize,
                in("x3") 0_usize,
                in("x4") 0_usize,
                inlateout("x8") 220_u64 => _, // SYS_clone
                lateout("x9") _,
                options(nostack),
            );
        }
        tid
    }

    /// Forks a child that setsid()s into its own group (unreachable by a
    /// kill(-pgid) aimed at its birth group), starts a worker thread, and
    /// exits only its main thread: the leader then reports `Z` in
    /// /proc/<pid>/stat with `Threads: 2` in /proc/<pid>/status while the
    /// worker keeps the thread group alive. The child runs only
    /// async-signal-safe raw syscalls — the harness is multithreaded, so it
    /// never allocates or locks after fork. The worker self-bounds at five
    /// seconds, so a failed pin cannot strand the shape, and its path is
    /// codegen-independent by construction (see clone_and_run_worker).
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn fork_zombie_leader_with_live_worker() -> i32 {
        let pid = unsafe { fork() };
        if pid != 0 {
            return pid;
        }
        if unsafe { setsid() } < 0 {
            exit_thread(2);
        }
        #[repr(align(16))]
        struct WorkerStack([u8; 65_536]);
        static mut WORKER_STACK: WorkerStack = WorkerStack([0; 65_536]);
        let top = unsafe {
            std::ptr::addr_of_mut!(WORKER_STACK.0)
                .cast::<u8>()
                .add(65_536)
        };
        // The worker gets a valid initial rsp (kernel requirement): the stack
        // is static, aligned, and outlives the worker (which by construction
        // never touches it).
        let worker = clone_and_run_worker(top);
        if worker < 0 {
            exit_thread(3);
        }
        exit_thread(0);
    }

    /// Linux rlimit pair for the test's RLIMIT_CORE guard (RLIMIT_CORE is 4).
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[repr(C)]
    struct Rlimit {
        cur: u64,
        max: u64,
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    unsafe extern "C" {
        fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
        fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
    }

    /// Reaps the forked zombie-leader shape even on a failed pin: kill the
    /// child's own escaped group (its worker thread included), then waitpid,
    /// recording the leader's wait status so the pin can assert the leader
    /// completed its own exit(0) — a worker crash is a fatal group signal
    /// (SIGSEGV, observed as wait status 0x8b in the broken rig) and would
    /// override it.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    struct ReapOnDrop<'a>(i32, &'a std::cell::Cell<Option<i32>>);

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    impl Drop for ReapOnDrop<'_> {
        fn drop(&mut self) {
            // SAFETY: the child setsid()ed, so -self.0 signals only its own
            // escaped group; self.0 is this process's direct forked child.
            let _ = unsafe { kill(-self.0, 9) };
            let mut status = 0;
            loop {
                // SAFETY: status is a live i32; self.0 is this process's child.
                let waited = unsafe { waitpid(self.0, &mut status, 0) };
                if waited == self.0 {
                    self.1.set(Some(status));
                    break;
                }
                if waited < 0
                    && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted
                {
                    break;
                }
            }
        }
    }

    /// Bounded wait for a pid to report the wanted state letter; the poll
    /// absorbs the fork/exit scheduling race.
    fn wait_for_state(pid: u32, wanted: u8) -> Option<Identity> {
        for _ in 0..200 {
            if let Ok(Some(item)) = identity(pid) {
                if item.state == wanted {
                    return Some(item);
                }
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        None
    }

    /// A live-host setsid escapee whose main thread exits while its worker
    /// thread keeps running: the consult must count the Z entry alive —
    /// counting it dead would report clean over surviving authored threads.
    /// The pin asserts survival, not presence: a rig whose worker crashes
    /// within milliseconds reads Threads: 2 only inside its signal-teardown
    /// window, so the consult must still see the worker after a settling
    /// delay well past that window; the worker then self-exits (never
    /// killed), so the leader's reaped status is its own exit(0) — a worker
    /// crash is a fatal group signal and would override it. A mutant
    /// that drops the thread-count consult turns this pin red, and so does
    /// the deterministic forged-Z pin below, which needs no fork rig at all.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn zombie_leader_with_live_threads_counts_as_alive() {
        // No cores around the fork: a rig regression must never dump the
        // harness's address space. The limit is restored before the harness continues.
        let mut saved = Rlimit { cur: 0, max: 0 };
        // SAFETY: saved is a live Rlimit; getrlimit only writes it.
        assert_eq!(unsafe { getrlimit(4, &mut saved) }, 0);
        let no_cores = Rlimit {
            cur: 0,
            max: saved.max,
        };
        // SAFETY: no_cores is a live Rlimit carrying the same hard limit.
        assert_eq!(unsafe { setrlimit(4, &no_cores) }, 0);
        let child = fork_zombie_leader_with_live_worker();
        // SAFETY: saved holds this process's own limit as read above.
        assert_eq!(unsafe { setrlimit(4, &saved) }, 0);
        assert!(child > 0, "fork failed");
        let pid = child as u32;
        let reaped = std::cell::Cell::new(None);
        {
            let _reap = ReapOnDrop(child, &reaped);
            let leader = wait_for_state(pid, b'Z').expect("zombie-leader shape never reported Z");
            // The asserted shape: state Z, escaped into its own group, with
            // the consult seeing the surviving worker thread.
            assert_eq!(leader.group, pid, "setsid escape: the shape's own group");
            assert_eq!(live_group(pid), Ok(true));
            // Survival, not presence: the worker must still hold the group at
            // Threads: 2 well after any signal-teardown window has closed.
            std::thread::sleep(Duration::from_millis(600));
            assert_eq!(
                live_group(pid),
                Ok(true),
                "worker thread did not survive the settling delay; the rig's shape is not real"
            );
            // The production scan must include this real Z leader with live
            // threads; a vanished-pid opener would silently exclude it.
            match scan() {
                Ok(items) => assert!(
                    items.iter().any(|item| item.pid == pid),
                    "live zombie-leader group missing from the production scan"
                ),
                Err(()) => eprintln!(
                    "host /proc is outside the helper's recording bounds; live zombie scan pin not exercised"
                ),
            }
            // The aliveness rule therefore counts the entry as surviving even
            // though its letter is Z and its group is not the recorded one.
            let prior = BTreeSet::new();
            assert_eq!(
                proc_entry_is_alive(
                    &leader,
                    pid.wrapping_add(1).max(2),
                    &prior,
                    std::process::id()
                ),
                Ok(true)
            );
            // The worker self-exits after its bounded nap; the leader then
            // drops from a held zombie (Threads: 2) to an ordinary one
            // (Threads: 1) without any kill, so its reaped status is its own
            // exit(0). A worker crash is a fatal group signal and overrides
            // that status (observed 0x8b in the broken rig).
            let mut released = false;
            for _ in 0..200 {
                if live_group(pid) == Ok(false) {
                    released = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            assert!(
                released,
                "worker never self-exited; the rig's loop is broken"
            );
        }
        let status = reaped.get().expect("ReapOnDrop waitpid recorded a status");
        assert_eq!(
            status & 0x7f,
            0,
            "leader died by signal (worker crashed): {status:#x}"
        );
        assert_eq!(
            (status >> 8) & 0xff,
            0,
            "leader exit code nonzero: {status:#x}"
        );
    }

    /// The deterministic kill for the no-consult mutant, without the fork
    /// rig: the harness's own live multithreaded /proc entry under a forged Z
    /// letter must read alive through the real status consult — no fork, no
    /// clone, no timing window. This mirrors the discriminating ordering pin
    /// in aliveness_keeps_the_self_baseline_and_group_rules with the opposite
    /// polarity.
    #[cfg(target_os = "linux")]
    #[test]
    fn forged_zombie_from_a_live_multithreaded_entry_counts_as_alive() {
        let this = identity(std::process::id())
            .unwrap()
            .expect("own /proc identity");
        assert_eq!(
            live_group(this.pid),
            Ok(true),
            "test harness must be multithreaded for the forged-Z pin to discriminate"
        );
        let forged = Identity {
            pid: this.pid,
            start: this.start,
            group: 9,
            session: 9,
            state: b'Z',
        };
        let prior = BTreeSet::new();
        assert_eq!(
            proc_entry_is_alive(&forged, 5, &prior, this.pid.wrapping_add(1).max(2)),
            Ok(true)
        );
    }

    /// The contrast: an ordinary exit-pending child is alone in its group —
    /// state Z with Threads: 1 — and must keep counting as dead, or every
    /// terminated command would wedge the two-clean-scans loop. A mutant whose
    /// consult always answers alive turns this pin red.
    #[test]
    fn single_threaded_zombie_counts_as_dead() {
        let mut child = Command::new("/bin/true").spawn().unwrap();
        let pid = child.id();
        let zombie = wait_for_state(pid, b'Z').expect("spawned child never reported Z");
        assert_eq!(live_group(pid), Ok(false));
        let prior = BTreeSet::new();
        assert_eq!(
            proc_entry_is_alive(
                &zombie,
                zombie.group.wrapping_add(1).max(2),
                &prior,
                std::process::id()
            ),
            Ok(false)
        );
        child.wait().unwrap();
    }

    /// A direct-argv launch with no program is refused before any fork or
    /// observable effect; the supervised pipeline never runs for it.
    #[test]
    fn launch_argv_refuses_empty_argv_before_forking() {
        assert_eq!(launch_argv(&[]), Err(()));
    }

    /// The gate classification: only a proven-gone peer routes to the
    /// truthful reap-and-report path — EPIPE on the release write (the peer
    /// endpoint closed) and ECONNRESET on the gate read (the peer died with
    /// the release byte unread). Every other failure stays an authority
    /// failure. A gated child holds its gate endpoint open until it reads the
    /// release byte, so neither error is reachable while it lives; the Linux
    /// values are pinned too, since the helper is always a Linux ELF.
    #[test]
    fn gate_release_classification_only_admits_a_gone_peer() {
        for gone in [
            std::io::Error::from(std::io::ErrorKind::BrokenPipe),
            std::io::Error::from_raw_os_error(32), // EPIPE
            std::io::Error::from(std::io::ErrorKind::ConnectionReset),
            std::io::Error::from_raw_os_error(104), // ECONNRESET
        ] {
            assert!(gate_peer_is_gone(&gone), "{gone:?}");
        }
        for error in [
            // write_all retries Interrupted internally; it never reaches here.
            std::io::Error::from_raw_os_error(4),   // EINTR
            std::io::Error::from_raw_os_error(105), // ENOBUFS
            std::io::Error::other("unexpected"),
        ] {
            assert!(!gate_peer_is_gone(&error), "{error:?}");
        }
    }
}
