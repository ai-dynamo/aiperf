// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Actual static authority payload flush and concurrent process-churn proofs.

use crate::docker_integration::authority_host::thread_group_survives_from;
use crate::execution::command_authority::BYTES as AUTHORITY_BYTES;
use crate::execution::contracts::execution::AUTHORITY_SOURCE_DIRECTORY;
use aiperf_core::clock::Clock;
use aiperf_eval::docker::{
    append_authority_mounts,
    process_probe::{drain_frames, parse_group, read_group},
};
use std::{io, time::Duration};
use tokio::{io::AsyncReadExt, process::Command};

const MAX_GROUP_HEADER_BYTES: usize = 65_536;

/// Whether this host's PID namespace overflows the launched helper's
/// recording bounds: the baseline scan in
/// the eval crate's `command-authority` helper refuses over 4096 live
/// identities — a Z/X entry counts only while its thread group survives
/// (the helper's `State:`/`Threads:` consult), and a
/// zombie whose group is gone never enters the baseline — and
/// the framed group header is bounded by [`MAX_GROUP_HEADER_BYTES`].
/// Past those bounds the helper exits before writing its header, so the
/// flush proof cannot be staged at all.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn authority_host_over_capacity() -> bool {
    use std::io::Read;
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return true;
    };
    let mut identities = 0_usize;
    let mut header_bytes = 0_usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Ok(pid) = name.parse::<u32>() else {
            continue;
        };
        // The liveness rule needs the state letter; an entry whose stat
        // cannot be read keeps counting.
        let mut dead_group_zombie = false;
        let mut start_len = None;
        if let Ok(file) = std::fs::File::open(format!("/proc/{pid}/stat")) {
            let mut stat = Vec::new();
            if file.take(4097).read_to_end(&mut stat).is_ok()
                && let Ok(text) = std::str::from_utf8(&stat)
                && let Some((_, rest)) = text.rsplit_once(") ")
            {
                let mut fields = rest.split_ascii_whitespace();
                if let (Some(state), Some(start)) = (fields.next(), fields.nth(18)) {
                    // Mirror the helper: a Z/X entry enters the baseline
                    // only while its thread group survives.
                    dead_group_zombie = matches!(state, "Z" | "X") && !thread_group_survives(pid);
                    start_len = Some(start.len());
                }
            }
        }
        if dead_group_zombie {
            continue;
        }
        identities += 1;
        if let Some(start_len) = start_len {
            // Matches the helper's ` {pid}:{start}` baseline identity.
            header_bytes += 1 + name.len() + 1 + start_len;
        }
    }
    // The helper fails at over 4096 live identities including its own
    // entry, which is reaped before this probe runs, and its framed header
    // also carries the fixed `AIPERF-PGID-v1 {pid} {start}` prefix, the
    // forked child's identity slot, and the trailing newline
    // (command-authority/main.rs).
    const HELPER_HEADER_FIXED_BYTES: usize = 96;
    identities + 1 > 4096 || header_bytes + HELPER_HEADER_FIXED_BYTES >= MAX_GROUP_HEADER_BYTES
}

/// The preflight mirrors successful `State:`/`Threads:` observations and
/// fresh-open dead confirmation. Errors, including vanish, conservatively
/// count alive without further opens instead of using the helper's policy.
/// The read carries the helper's own 1 MiB bound (`read_threads` refuses
/// past it): past the bound the helper's consult fails the whole scan
/// closed, while this probe only counts that entry: the outcome differs
/// and need not trigger an over-capacity skip. Other unreadable or
/// malformed statuses answer "survives" to favor over-counting, which
/// skips a proof the helper might have served,
/// while an under-counted host would panic a proof the helper refused.
/// (Kernel-emitted status stays well under the bound — `Groups:` is the
/// only task-influenced field before `Threads:` and caps near
/// NGROUPS_MAX, about 700 KiB — so the bound arm is defense-in-depth.)
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn thread_group_survives(pid: u32) -> bool {
    thread_group_survives_from(|| std::fs::File::open(format!("/proc/{pid}/status")))
}

/// Whether the launched command's exact recorded identity is still alive:
/// its process-group leader is present in /proc with the framed start time
/// and is not a zombie. A helper that buffers output until command
/// completion can frame the payload only after waitpid has reaped this
/// identity, so this check is the deterministic form of "payload observed
/// before child exit".
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn authored_identity_live(pgid: u32, start: u64) -> bool {
    let Ok(text) = std::fs::read_to_string(format!("/proc/{pgid}/stat")) else {
        return false;
    };
    let Some((_, rest)) = text.rsplit_once(") ") else {
        return false;
    };
    let fields = rest.split_ascii_whitespace().collect::<Vec<_>>();
    fields.len() > 19
        && fields[19].parse::<u64>().ok() == Some(start)
        && !matches!(fields[0], "Z" | "X")
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[tokio::test]
async fn authority_helper_flushes_short_payload_before_child_completion() {
    use std::process::Stdio;

    let workspace = tempfile::tempdir().unwrap();
    if AUTHORITY_BYTES.is_empty() {
        eprintln!("static command-authority helper unavailable: payload-flush proof not exercised");
        return;
    }
    append_authority_mounts(&mut Vec::new(), workspace.path(), None).unwrap();
    let helper = workspace
        .path()
        .join(AUTHORITY_SOURCE_DIRECTORY)
        .join("command-authority");
    let clock = aiperf_core::clock::RealClock::new();
    // A launch dies before its identity header only when the helper itself
    // cannot run: a host past the helper's recording bounds cannot be
    // recorded at all, and a transient spawn/exec failure can still race the
    // launch. (The churn race — a process reaped mid-scan failing the
    // helper's /proc/<pid>/stat open or read with ENOENT/ESRCH, so the
    // helper exited 79 with zero stdout bytes — is closed on this launch
    // path: the scan skips a mid-scan vanish, proven by the
    // churn tripwire below.) Neither is a flush
    // regression, so a pre-header death relaunches a bounded number of
    // times; only a host measurably past those bounds degrades the proof,
    // matching the static-helper precedent above.
    let mut attempts = 0_u32;
    let (mut child, mut source, group) = loop {
        attempts += 1;
        // execve of the just-staged static helper can transiently report
        // ETXTBSY on a loaded host (a concurrent fork can hold the staging
        // write descriptor until its own exec); retry briefly, then surface
        // the OS error.
        let mut child = {
            let mut spawns = 0_u32;
            loop {
                match Command::new(&helper)
                    .args(["launch", "printf partial; sleep 3; exit 137"])
                    .env_clear()
                    .env("HOME", workspace.path())
                    .env("PATH", "/usr/bin:/bin")
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .kill_on_drop(true)
                    .spawn()
                {
                    Ok(child) => break child,
                    Err(error)
                        if error.kind() == io::ErrorKind::ExecutableFileBusy && spawns < 50 =>
                    {
                        spawns += 1;
                        clock.clone().sleep(20_000_000).await;
                    }
                    Err(error) => panic!("authority helper spawn failed: {error}"),
                }
            }
        };
        let mut source = child.stdout.take().unwrap();
        let header = {
            let read = read_group(&mut source);
            tokio::pin!(read);
            tokio::select! {
                result = &mut read => Some(result),
                () = clock.clone().sleep(30_000_000_000) => None,
            }
        };
        match header {
            Some(Ok(group)) => break (child, source, group),
            Some(Err(error)) => {
                // Reap so the failure can report the helper's exit status.
                let status = child.wait().await;
                if error.kind() == io::ErrorKind::UnexpectedEof {
                    if authority_host_over_capacity() {
                        eprintln!(
                            "authority helper cannot record this host's PID namespace (live baseline identity count or group header byte bound exceeded); payload-flush proof not exercised: {error}"
                        );
                        return;
                    }
                    if attempts < 3 {
                        eprintln!(
                            "authority helper died before its identity header (attempt {attempts}, exit {status:?}); relaunching"
                        );
                        continue;
                    }
                }
                panic!(
                    "authority helper did not complete its identity header ({attempts} attempt(s), exit {status:?}): {error}"
                );
            }
            None => {
                child.kill().await.unwrap();
                child.wait().await.unwrap();
                panic!(
                    "authority helper produced no identity header within the wedge guard (attempt {attempts})"
                );
            }
        }
    };

    // The flush proof is read off the framed wire, not off a wall clock. The
    // helper flushes every payload frame and the authored completion as each
    // is produced, and it frames completion only from waitpid, so the short
    // payload must be observed while the launched command's recorded identity
    // is still alive, ahead of any completion frame. A helper that buffered
    // the payload until command completion can frame it only after that
    // identity was reaped, and wire order alone cannot see that: order is
    // preserved. The identity check is the deterministic pin.
    let mut payload = Vec::new();
    let mut completion_before_payload = None;
    let mut helper_running_at_payload = None;
    let mut command_alive_at_payload = None;
    let mut completion = None;
    let mut trailing = Vec::new();
    let observed = {
        let proof = async {
            while payload.len() < b"partial".len() {
                let kind = source.read_u8().await?;
                let length = source.read_u32_le().await? as usize;
                match (kind, length) {
                    (1, 1..=8192) => {
                        let mut chunk = vec![0_u8; length];
                        source.read_exact(&mut chunk).await?;
                        payload.extend_from_slice(&chunk);
                    }
                    (2, 4) => {
                        let code = source.read_i32_le().await?;
                        if !(0..=255).contains(&code) {
                            return Err(io::Error::other(
                                "invalid private command authority frame",
                            ));
                        }
                        completion_before_payload = Some(code);
                        break;
                    }
                    _ => {
                        return Err(io::Error::other("invalid private command authority frame"));
                    }
                }
            }
            if completion_before_payload.is_none() {
                helper_running_at_payload = child.try_wait().ok().map(|status| status.is_none());
                command_alive_at_payload = Some(authored_identity_live(group.pgid, group.start));
                // The production deframer consumes the authored completion to EOF.
                drain_frames(&mut source, &mut trailing, &mut completion).await?;
            }
            Ok(())
        };
        tokio::pin!(proof);
        // Only a wedged helper or host outwaits the guard: the authored child
        // self-bounds at three seconds and every helper write precedes its wait.
        tokio::select! {
            result = &mut proof => Some(result),
            () = clock.clone().sleep(30_000_000_000) => None,
        }
    };
    // The finite authored sleep also bounds descendants if an assertion fails.
    // Reap before asserting so the negative regression does not strand the
    // actual helper or child.
    let mut remainder = Vec::new();
    let finished = tokio::select! {
        result = async {
            source.read_to_end(&mut remainder).await?;
            child.wait().await
        } => Some(result),
        () = clock.clone().sleep(5_000_000_000) => None,
    };
    if finished.is_none() {
        child.kill().await.unwrap();
        child.wait().await.unwrap();
    }
    let Some(observation) = observed else {
        panic!(
            "authority helper produced no framed payload within the wedge guard (payload so far: {payload:?})"
        );
    };
    if let Err(error) = observation {
        panic!("authority stream failed before the framed run completed: {error}");
    }
    assert!(
        completion_before_payload.is_none(),
        "completion frame {completion_before_payload:?} arrived before the short payload was fully observed (observed payload: {payload:?})"
    );
    assert_eq!(payload, b"partial");
    assert_eq!(
        command_alive_at_payload,
        Some(true),
        "the launched command's recorded identity (pgid {}, start {}) was already reaped when its payload was observed: the helper buffered instead of flushing",
        group.pgid,
        group.start
    );
    assert_eq!(
        helper_running_at_payload,
        Some(true),
        "payload was inspected before child exit"
    );
    assert_eq!(completion, Some(137));
    assert!(
        trailing.is_empty(),
        "payload frames after the flush: {trailing:?}"
    );
    let status = finished
        .expect("authority helper wedged after a completed proof; killed")
        .expect("authority helper wait failed after a completed proof");
    assert!(status.success());
}

/// The production /proc scan must survive process churn end to end: the
/// earlier failure signature (helper exit 79 with zero bytes written under
/// ordinary churn) must not occur. The test generates its own churn — two rate-limited threads
/// reaping short-lived processes for the whole window — so it does not
/// depend on host background noise, and it fails if the churn itself was
/// vacuous. The rate limit keeps the fork storm from starving the
/// timing-sensitive siblings in a full-suite run; the deterministic
/// mechanism pins live in the helper's own source tests (driven by
/// `command_authority_source_unit_tests`). Every launch must
/// frame a parseable identity header and the launched command's authored
/// completion.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn authority_proc_scan_tolerates_mid_scan_exits_under_churn() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    };

    if AUTHORITY_BYTES.is_empty() {
        eprintln!("static command-authority helper unavailable: churn proof not exercised");
        return;
    }
    if authority_host_over_capacity() {
        eprintln!(
            "authority helper cannot record this host's PID namespace (live baseline identity count or group header byte bound exceeded); churn proof not exercised"
        );
        return;
    }
    if let Err(error) = std::process::Command::new("true").status() {
        eprintln!("short-lived process spawn unavailable ({error}); churn proof not exercised");
        return;
    }

    let workspace = tempfile::tempdir().unwrap();
    append_authority_mounts(&mut Vec::new(), workspace.path(), None).unwrap();
    let helper = workspace
        .path()
        .join(AUTHORITY_SOURCE_DIRECTORY)
        .join("command-authority");

    let stop = Arc::new(AtomicBool::new(false));
    let churned = Arc::new(AtomicU64::new(0));
    struct ChurnGuard(Vec<std::thread::JoinHandle<()>>, Arc<AtomicBool>);
    impl Drop for ChurnGuard {
        fn drop(&mut self) {
            self.1.store(true, Ordering::Relaxed);
            for handle in self.0.drain(..) {
                handle.join().unwrap();
            }
        }
    }
    let _churn = ChurnGuard(
        (0..2)
            .map(|_| {
                let stop = Arc::clone(&stop);
                let churned = Arc::clone(&churned);
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        if std::process::Command::new("true").status().is_ok() {
                            churned.fetch_add(1, Ordering::Relaxed);
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                })
            })
            .collect(),
        Arc::clone(&stop),
    );

    const LAUNCHES: u32 = 200;
    let mut deaths = Vec::new();
    for launch in 0..LAUNCHES {
        // The staged helper is written once before the loop and no fork
        // holds its descriptor, but mirror the flush proof's bounded
        // ETXTBSY retry so a loaded host cannot flake the launch.
        let mut spawns = 0_u32;
        let output = loop {
            match std::process::Command::new(&helper)
                .args(["launch", "true"])
                .env_clear()
                .env("HOME", workspace.path())
                .env("PATH", "/usr/bin:/bin")
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .output()
            {
                Ok(output) => break output,
                Err(error) if error.kind() == io::ErrorKind::ExecutableFileBusy && spawns < 50 => {
                    spawns += 1;
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(error) => panic!("authority helper spawn failed: {error}"),
            }
        };
        let bytes = output.stdout;
        // The helper death signature: exit 79 with zero bytes written.
        if output.status.code() != Some(0) || bytes.is_empty() {
            deaths.push((launch, output.status.code(), bytes.len()));
            continue;
        }
        assert!(
            bytes.starts_with(b"AIPERF-PGID-v1 "),
            "launch {launch}: missing identity header"
        );
        let newline = bytes.iter().position(|byte| *byte == b'\n').unwrap();
        parse_group(&bytes[..newline]).unwrap_or_else(|error| {
            panic!("launch {launch}: unparseable identity header: {error}")
        });
        assert!(
            bytes.ends_with(&[2, 4, 0, 0, 0, 0, 0, 0, 0]),
            "launch {launch}: missing authored exit-0 completion frame"
        );
    }
    let churned = churned.load(Ordering::Relaxed);
    // Host-fair non-vacuity floor: at least one reaped short-lived process
    // per helper launch on average. An absolute count is not portable
    // (slower hosts spawn at lower rates but helper launches slow
    // proportionally, keeping the ratio meaningful).
    assert!(
        churned >= u64::from(LAUNCHES),
        "churn threads reaped only {churned} short-lived processes across {LAUNCHES} launches; the proof was vacuous"
    );
    assert!(
        deaths.is_empty(),
        "authority helper died mid-scan under churn: {deaths:?} \
             out of {LAUNCHES} launches, {churned} churned processes"
    );
    println!(
        "churn proof: {LAUNCHES} launches, 0 deaths, {churned} short-lived processes reaped during the window"
    );
}
