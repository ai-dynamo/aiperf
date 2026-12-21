// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-binary pins for the command authority's direct-argv launch mode:
//! exact argv execution without a task shell, the framed completion code
//! (including an authored exit 124, which is not a deadline), and the proven
//! process-group stop used by health-probe timeout settlement.
//!
//! The group-stop proof runs inside a scratch Docker container. The
//! terminate contract (no live group member or new process may survive) assumes the dedicated task
//! container's pid namespace: any process born after the recorded baseline
//! can only be a launched-group descendant, so the two-clean-scans rule
//! fail-closed treats every such process as a possible setsid escapee. On a
//! SHARED host the same rule is starved by foreign churn — an unrelated
//! sshd or compiler born in the baseline-to-terminate gap is
//! indistinguishable from an escapee — so the proof is pinned here in the
//! environment the contract assumes, never on the shared pid namespace.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

use std::{
    io::{BufRead, BufReader, Read},
    os::unix::fs::PermissionsExt,
    process::{Command, Stdio},
    sync::atomic::{AtomicU32, Ordering},
};

use aiperf_eval::execution::command_authority::BYTES;

struct HelperBinary {
    _workspace: tempfile::TempDir,
    path: std::path::PathBuf,
}

impl HelperBinary {
    fn stage() -> Self {
        assert!(
            !BYTES.is_empty(),
            "this build embeds no command authority; install the musl toolchain and rebuild"
        );
        let workspace = tempfile::tempdir().unwrap();
        let path = workspace.path().join("command-authority");
        std::fs::write(&path, BYTES).unwrap();
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&path, permissions).unwrap();
        Self {
            _workspace: workspace,
            path,
        }
    }

    fn run(&self, arguments: &[&str]) -> std::process::Output {
        // Freshly staged helper binaries can transiently fail exec with
        // ETXTBSY on copy-up filesystems (overlayfs CI runners); retry the
        // exact same launch briefly rather than changing what is asserted.
        let mut attempt = 0;
        loop {
            match Command::new(&self.path)
                .args(arguments)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()
            {
                Err(error)
                    if error.kind() == std::io::ErrorKind::ExecutableFileBusy && attempt < 20 =>
                {
                    attempt += 1;
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
                result => return result.unwrap(),
            }
        }
    }
}

static CONTAINER_SEQ: AtomicU32 = AtomicU32::new(0);

/// A scratch Docker container standing in for the terminate proof's
/// contracted environment: a dedicated pid namespace whose only resident is
/// the authority in framed-v2 supervisor mode as PID 1 (it blocks reading
/// the container's held-open stdin), with the launched group exec'd in on
/// top. The image is an empty rootfs imported from a bare end-of-archive
/// tar, so no venue needs a registry pull; the staged helper is copied in.
struct ProofContainer {
    name: String,
    image: String,
    _helper: HelperBinary,
}

impl ProofContainer {
    /// Returns None when the venue has no Docker daemon; the proof cannot
    /// run hermetically on a shared pid namespace, so callers skip there.
    fn start(helper: HelperBinary) -> Option<Self> {
        // Plain `docker info`, no format string: `docker info --format ...`
        // exits 0 against an unreachable daemon (the error goes to stderr),
        // which would fail the proof tests at image import instead of
        // skipping them; the bare command fails nonzero as required.
        let available = Command::new("docker")
            .arg("info")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if !available {
            eprintln!(
                "skipping: the terminate proof pins the dedicated-container \
                 contract and needs a Docker daemon"
            );
            return None;
        }
        // The daemon may be shared, so uniqueness needs more than a process id.
        let unique = format!(
            "{}-{}-{}",
            std::process::id(),
            CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let image = format!("aiperf-authority-proof-{unique}");
        // A bare end-of-archive marker (two zero blocks) is a valid empty tar.
        let archive = helper._workspace.path().join("empty.tar");
        std::fs::write(&archive, [0u8; 1024]).unwrap();
        assert!(
            Command::new("docker")
                .arg("import")
                .arg(&archive)
                .arg(&image)
                .output()
                .unwrap()
                .status
                .success(),
            "docker import of the scratch image"
        );
        let name = format!("term-proof-{unique}");
        let created = Command::new("docker")
            .args(["create", "--name", &name, "-i"])
            .arg(&image)
            .args(["/command-authority", "framed-v2"])
            .output()
            .unwrap();
        assert!(
            created.status.success(),
            "docker create: {}",
            String::from_utf8_lossy(&created.stderr)
        );
        let copied = Command::new("docker")
            .arg("cp")
            .arg(&helper.path)
            .arg(format!("{name}:/command-authority"))
            .output()
            .unwrap();
        assert!(
            copied.status.success(),
            "docker cp: {}",
            String::from_utf8_lossy(&copied.stderr)
        );
        assert!(
            Command::new("docker")
                .args(["start", &name])
                .output()
                .unwrap()
                .status
                .success(),
            "docker start {name}"
        );
        Some(Self {
            name,
            image,
            _helper: helper,
        })
    }

    /// docker exec with stdin held open by the returned Child: the helper's
    /// framed-v2 payload blocks reading stdin until the Child is dropped.
    fn spawn(&self, arguments: &[&str]) -> std::process::Child {
        Command::new("docker")
            .args(["exec", "-i", &self.name])
            .args(arguments)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    }

    fn output(&self, arguments: &[&str]) -> std::process::Output {
        Command::new("docker")
            .args(["exec", &self.name])
            .args(arguments)
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }
}

impl Drop for ProofContainer {
    fn drop(&mut self) {
        let _ = Command::new("docker")
            .args(["rm", "-f", &self.name])
            .output();
        let _ = Command::new("docker").args(["rmi", &self.image]).output();
    }
}

/// The recorded header of an in-container launch: the group identity the
/// proof terminates and the baseline it was recorded against.
struct LaunchedGroup {
    child: std::process::Child,
    stdout: BufReader<std::process::ChildStdout>,
    pgid: String,
    start: String,
    baseline: String,
}

impl ProofContainer {
    fn launch_framed_payload(&self) -> LaunchedGroup {
        // The payload is the authority's framed-v2 supervisor mode: it
        // blocks reading the launch's held-open stdin, so the recorded group
        // lives until the terminate proof kills it.
        let mut child = self.spawn(&[
            "/command-authority",
            "launch-argv",
            "/command-authority",
            "framed-v2",
        ]);
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut header = String::new();
        stdout.read_line(&mut header).unwrap();
        let mut fields = header.split_ascii_whitespace();
        assert_eq!(fields.next(), Some("AIPERF-PGID-v1"));
        let pgid = fields.next().unwrap().to_owned();
        let start = fields.next().unwrap().to_owned();
        let baseline = fields.collect::<Vec<_>>().join(" ");
        LaunchedGroup {
            child,
            stdout,
            pgid,
            start,
            baseline,
        }
    }
}

/// Supervised output frames and authenticated completion after header validation.
struct LaunchStream {
    output: Vec<u8>,
    completion: i32,
}

fn parse_launch_stream(bytes: &[u8]) -> LaunchStream {
    let newline = bytes.iter().position(|byte| *byte == b'\n').unwrap();
    let header = std::str::from_utf8(&bytes[..newline]).unwrap();
    let mut fields = header.split_ascii_whitespace();
    assert_eq!(fields.next(), Some("AIPERF-PGID-v1"));
    let pgid = fields.next().unwrap().to_owned();
    let start = fields.next().unwrap().to_owned();
    let baseline = fields.collect::<Vec<_>>().join(" ");
    assert!(
        baseline
            .split_ascii_whitespace()
            .any(|field| field == format!("{pgid}:{start}")),
        "the recorded group leader must be in its own baseline"
    );
    let mut output = Vec::new();
    let mut completion = None;
    let mut rest = &bytes[newline + 1..];
    while !rest.is_empty() {
        assert!(rest.len() >= 5, "truncated frame prefix");
        let kind = rest[0];
        let length = u32::from_le_bytes(rest[1..5].try_into().unwrap()) as usize;
        rest = &rest[5..];
        assert!(rest.len() >= length, "truncated frame payload");
        match kind {
            1 => output.extend_from_slice(&rest[..length]),
            2 => {
                assert_eq!(length, 4);
                assert!(completion.is_none(), "duplicate completion frame");
                completion = Some(i32::from_le_bytes(rest[..4].try_into().unwrap()));
            }
            other => panic!("unknown frame kind {other}"),
        }
        rest = &rest[length..];
    }
    LaunchStream {
        output,
        completion: completion.expect("stream ended without a completion frame"),
    }
}

#[test]
fn launch_argv_execs_the_exact_argv_and_frames_the_exact_exit_code() {
    let helper = HelperBinary::stage();
    // The script must reach the interpreter as ONE argv element. Authored
    // exits 79 and 124 are neither authority failures nor supervisor deadlines.
    for code in [79, 124] {
        let script = format!("printf '%s-%s' one two; exit {code}");
        let result = helper.run(&["launch-argv", "/bin/sh", "-c", &script]);
        assert!(result.status.success(), "launcher exits 0: {result:?}");
        let stream = parse_launch_stream(&result.stdout);
        assert_eq!(stream.output, b"one-two");
        assert_eq!(stream.completion, code);
    }
}

#[test]
fn launch_argv_refuses_empty_and_unexecutable_argv() {
    let helper = HelperBinary::stage();
    let empty = helper.run(&["launch-argv"]);
    assert_eq!(empty.status.code(), Some(79));
    let missing = helper.run(&["launch-argv", "/definitely/missing/binary"]);
    assert_eq!(missing.status.code(), Some(79));
}

#[test]
fn termination_refusal_diagnostics_do_not_echo_supplied_arguments() {
    let helper = HelperBinary::stage();
    let result = helper.run(&[
        "terminate",
        "private-command-canary",
        "private-start-canary",
        "private-baseline-canary",
    ]);
    assert_eq!(result.status.code(), Some(79));
    assert!(result.stdout.is_empty());
    assert_eq!(result.stderr, b"authority terminate stage=validation\n");
}

#[test]
fn terminate_proves_the_launched_group_stopped() {
    let Some(container) = ProofContainer::start(HelperBinary::stage()) else {
        return;
    };
    let mut launched = container.launch_framed_payload();

    let termination = container.output(&[
        "/command-authority",
        "terminate",
        &launched.pgid,
        &launched.start,
        &launched.baseline,
    ]);
    assert!(
        termination.status.success(),
        "the recorded group stop is proven: {termination:?}"
    );

    let mut rest = Vec::new();
    launched.stdout.read_to_end(&mut rest).unwrap();
    let status = launched.child.wait().unwrap();
    assert!(
        status.success(),
        "launcher exits 0 after the proof: {status:?}"
    );
    // 128 + SIGKILL: the recorded completion of a terminated group.
    let mut completion = None;
    let mut frames = rest.as_slice();
    while !frames.is_empty() {
        let length = u32::from_le_bytes(frames[1..5].try_into().unwrap()) as usize;
        if frames[0] == 2 {
            completion = Some(i32::from_le_bytes(
                frames[5..5 + length].try_into().unwrap(),
            ));
        }
        frames = &frames[5 + length..];
    }
    assert_eq!(completion, Some(137));
}

/// The other half of the contract, pinned against the shape the shared
/// venue produces on its own: a process born after the recorded baseline is
/// indistinguishable from a setsid escapee of the recorded group, so the
/// two-clean-scans proof must exhaust — never report clean — while one
/// lives, even though kill(-pgid) verifiably stops the group itself. This
/// is the deterministic form of the shared-pod starvation that made the
/// positive pin flaky (one planted post-baseline process exhausts all 100
/// scans; measured 3/3 on a cloud test host).
#[test]
fn terminate_fails_closed_while_a_post_baseline_process_lives() {
    let Some(container) = ProofContainer::start(HelperBinary::stage()) else {
        return;
    };
    let mut launched = container.launch_framed_payload();

    // A foreign resident born after the recorded baseline. Reading its launch
    // header proves admission inside the container; spawning the Docker client
    // (or sleeping after it) does not. Keep stdin open throughout termination.
    // This launches a separate group, so terminating `launched` cannot kill it.
    let mut foreign = container.launch_framed_payload();
    assert!(
        !launched
            .baseline
            .split_ascii_whitespace()
            .any(|identity| identity == format!("{}:{}", foreign.pgid, foreign.start)),
        "the foreign group must not belong to the recorded baseline"
    );

    let termination = container.output(&[
        "/command-authority",
        "terminate",
        &launched.pgid,
        &launched.start,
        &launched.baseline,
    ]);
    assert_eq!(termination.status.code(), Some(79), "{termination:?}");
    let stderr = String::from_utf8_lossy(&termination.stderr);
    assert!(
        stderr.contains("stage=exhausted"),
        "the proof must refuse, not report clean, over a post-baseline process: {stderr}"
    );
    // Pin *which* process caused the exhaustion. `prior=false` means the
    // escapee was found outside the recorded baseline, which is the condition
    // this test exists to prove. Without it, a member of the launched group
    // surviving SIGKILL would exhaust the same stage and satisfy the two
    // assertions above -- a real product failure reported as a pass.
    assert!(
        stderr.contains("prior=false"),
        "exhaustion must come from the foreign post-baseline process, not from a \
         launched-group member surviving termination: {stderr}"
    );

    // Reap the Docker clients; the container's Drop removes any residents.
    let _ = foreign.child.kill();
    let _ = foreign.child.wait();
    let _ = launched.child.kill();
    let _ = launched.child.wait();
}
