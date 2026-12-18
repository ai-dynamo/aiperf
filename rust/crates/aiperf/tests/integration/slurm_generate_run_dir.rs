// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf slurm generate` must refuse a run directory the launch step cannot
//! create, before `sbatch` spends an allocation.
//!
//! The launch step creates the run root with `mkdir` and then its private
//! incarnation with `mkdir` inside that root, so a directory this user cannot
//! write to fails only at launch time — after the allocation is granted — and
//! the bare `Permission denied (os error 13)` it reports names no path.
//! Generation is the only place that can report it cheaply.
//!
//! # Why this fixture drops privileges
//!
//! A `0555` directory is not by itself unwritable: a root process (or any
//! process holding `CAP_DAC_OVERRIDE`) writes through it and `mkdir` succeeds.
//! A test that only created a `0555` directory would therefore be **green on
//! nothing** under a root CI runner — it would assert a refusal that a binary lacking the check
//! also produced, or, worse, assert a refusal that never happens. So
//! when this test runs as root it re-executes the binary under an unprivileged
//! uid, which is the only way to make the permission bits mean what the test
//! says they mean.

#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A valid run config keeps structural preflight from masking the run-directory
/// admission behavior these tests exercise.
const VALID_CONFIG: &str = "benchmark: {model: mock-model, profiling: {requests: 1}}\n";

/// The identity the binary under test must run as, or `None` when this test
/// already runs unprivileged.
///
/// Root bypasses the permission bits the fixture relies on, so drop to the
/// conventional `nobody` uid/gid; otherwise the test process is already the
/// unprivileged user whose bits are being tested.
fn unprivileged_identity() -> Option<(u32, u32)> {
    // SAFETY: geteuid/getegid take no arguments and do not mutate process state.
    let euid = unsafe { libc::geteuid() };
    (euid == 0).then_some((65534, 65534))
}

/// A config file plus a parent directory for the run root.
struct Fixture {
    _root: tempfile::TempDir,
    config: PathBuf,
    parent: PathBuf,
    /// A writable stand-in for `$HOME`/`$TMPDIR`, so the binary under test does
    /// not fail on an inherited root-only home when it runs as another uid.
    scratch: PathBuf,
}

impl Fixture {
    /// `parent_mode` is the mode of the directory that must hold the run root.
    fn new(parent_mode: u32) -> Self {
        let root = tempfile::tempdir().expect("fixture root");
        // The binary may run as another uid, so the fixture must be traversable
        // and the config readable by it.
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o755))
            .expect("make fixture root traversable");
        let config = root.path().join("benchmark.yaml");
        std::fs::write(&config, VALID_CONFIG).expect("write config fixture");
        std::fs::set_permissions(&config, std::fs::Permissions::from_mode(0o644))
            .expect("make config readable");
        let parent = root.path().join("runs");
        std::fs::create_dir(&parent).expect("create run-root parent");
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(parent_mode))
            .expect("set run-root parent mode");
        let scratch = root.path().join("scratch");
        std::fs::create_dir(&scratch).expect("create scratch");
        std::fs::set_permissions(&scratch, std::fs::Permissions::from_mode(0o777))
            .expect("make scratch writable");
        Self {
            _root: root,
            config,
            parent,
            scratch,
        }
    }
}

/// Hand `path` to the unprivileged identity so the ownership check, not the
/// ownership mismatch, is what the case exercises.
fn hand_to_unprivileged(path: &Path) {
    if let Some((uid, gid)) = unprivileged_identity() {
        std::os::unix::fs::chown(path, Some(uid), Some(gid)).expect("hand fixture to unprivileged");
    }
}

/// The path the refusal names: `generate` resolves ancestor symlinks before
/// checking, so a fixture under a symlinked temp root (`/var` on macOS) must be
/// compared in its canonical form, not as `tempfile` spelled it.
fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).expect("canonicalize fixture path")
}

fn generate(fixture: &Fixture, run_dir: &Path) -> Output {
    let config = fixture.config.to_string_lossy().into_owned();
    let run_dir = run_dir.to_string_lossy().into_owned();
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args([
            "slurm",
            "generate",
            "--config",
            config.as_str(),
            "--worker-groups",
            "2",
            "--run-dir",
            run_dir.as_str(),
        ])
        .env("AIPERF_PYTHON", "this-python-does-not-exist")
        .env("HOME", &fixture.scratch)
        .env("TMPDIR", &fixture.scratch);
    if let Some((uid, gid)) = unprivileged_identity() {
        command.uid(uid).gid(gid);
    }
    command.output().expect("spawn aiperf slurm generate")
}

/// The defect: an absent run root under a parent this user cannot write to.
///
/// Generation must refuse up front: otherwise it would exit 0 and emit a script
/// whose `slurm run --launch` fails with `Permission denied (os error 13)` after
/// `sbatch` grants the allocation.
#[test]
fn run_root_under_an_unwritable_parent_is_refused_at_generation() {
    let fixture = Fixture::new(0o555);
    let run_dir = fixture.parent.join("aiperf-slurm-run");

    let output = generate(&fixture, &run_dir);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert_ne!(
        output.status.code(),
        Some(0),
        "generation must not succeed for a run directory the launch step cannot create\n\
         stderr:\n{stderr}\nstdout:\n{stdout}"
    );
    assert!(
        stderr.contains("does not admit a new entry"),
        "the refusal must say the parent cannot hold the run root:\n{stderr}"
    );
    assert!(
        stderr.contains(&canonical(&fixture.parent).display().to_string()),
        "the refusal must name the parent that cannot hold the run root:\n{stderr}"
    );
    assert!(
        stdout.is_empty(),
        "no script may be emitted for an unrunnable run directory:\n{stdout}"
    );
}

/// The same defect one level in: an existing run root this user cannot write
/// to. The launch step creates its private incarnation *inside* the root, so a
/// read-only root fails at launch exactly like an uncreatable one.
#[test]
fn existing_read_only_run_root_is_refused_at_generation() {
    let fixture = Fixture::new(0o755);
    let run_dir = fixture.parent.join("aiperf-slurm-run");
    std::fs::create_dir(&run_dir).expect("create run root");
    hand_to_unprivileged(&run_dir);
    std::fs::set_permissions(&run_dir, std::fs::Permissions::from_mode(0o555))
        .expect("make run root read-only");

    let output = generate(&fixture, &run_dir);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert_ne!(
        output.status.code(),
        Some(0),
        "generation must not succeed for a run root the launch step cannot write to\n\
         stderr:\n{stderr}\nstdout:\n{stdout}"
    );
    assert!(
        stderr.contains("does not admit a new entry"),
        "the refusal must say the run root cannot be written in:\n{stderr}"
    );
    assert!(
        stderr.contains("creates its private incarnation inside it"),
        "the refusal must come from the existing-root arm, not the \
         uncreatable-parent arm:\n{stderr}"
    );
    assert!(
        stderr.contains(&canonical(&run_dir).display().to_string()),
        "the refusal must name the existing run root it cannot write in:\n{stderr}"
    );
    assert!(
        stdout.is_empty(),
        "no script may be emitted for an unrunnable run directory:\n{stdout}"
    );
}

/// The control: a run root the launch step *can* create must still generate.
/// Without this, a pre-flight that refused everything would look like a fix.
#[test]
fn a_writable_parent_still_generates_the_script() {
    // World-writable so the unprivileged identity used by the refusal cases can
    // also create here; this is the shape of an ordinary shared scratch root.
    let fixture = Fixture::new(0o777);
    let run_dir = fixture.parent.join("aiperf-slurm-run");

    let output = generate(&fixture, &run_dir);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert_eq!(
        output.status.code(),
        Some(0),
        "a writable run-root parent must still generate\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("exec aiperf slurm run --launch"),
        "the generated script must still invoke the launch step:\n{stdout}"
    );
}

/// The ordinary `~/runs` shape: an owner-writable `0755` parent, not a shared
/// world-writable scratch root. The control above proves a `0777` parent
/// generates, so a predicate that additionally demanded group or other write
/// would still pass it; this case is decided by the owner class alone.
#[test]
fn an_owner_writable_0755_parent_still_generates_the_script() {
    let fixture = Fixture::new(0o755);
    // Made owner-writable for the identity the binary runs as, so the owner class
    // is what admits the run root.
    hand_to_unprivileged(&fixture.parent);
    let run_dir = fixture.parent.join("aiperf-slurm-run");

    let output = generate(&fixture, &run_dir);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert_eq!(
        output.status.code(),
        Some(0),
        "a 0755 owner-writable run-root parent must still generate\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("exec aiperf slurm run --launch"),
        "the generated script must still invoke the launch step:\n{stdout}"
    );
}

/// `access(2)`, not a mode-bit test, decides admission.
///
/// Every case above is decided identically by a predicate that reads the
/// owner/group/other bits, so none of them would catch a regression to one.
/// This fixture does: the run-root parent is `0770` owned by root while the
/// binary runs as `nobody`, so `nobody` falls in the *other* class, which is
/// `---` — yet a named-user POSIX ACL grants it `rwx`, and `mkdir` succeeds
/// there. A mode-bit test refuses the directory that the launch step can
/// actually create in; `access(2)` asks the kernel the same question `mkdir`
/// will. The control half (the same directory before the ACL is applied) is
/// refused, so the ACL is demonstrably what changes the answer.
///
/// The fixture needs a directory owned by another uid, which takes root, plus
/// `setfacl`; it skips (loudly) where it cannot build them. The mode-bit-decided
/// cases above still cover the predicate's ordinary behaviour there.
#[test]
fn a_named_user_acl_admits_where_the_mode_bits_deny() {
    let Some((uid, _gid)) = unprivileged_identity() else {
        eprintln!("skipping: the ACL fixture needs a foreign-owned directory, which takes root");
        return;
    };
    let has_setfacl = Command::new("setfacl")
        .arg("--version")
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false);
    if !has_setfacl {
        eprintln!("skipping: setfacl is unavailable");
        return;
    }

    let fixture = Fixture::new(0o770);
    let run_dir = fixture.parent.join("aiperf-slurm-run");
    // The run root is deliberately absent, so resolve the existing parent and
    // append its final component just as generation does.
    let expected_run_dir = canonical(&fixture.parent).join(
        run_dir
            .file_name()
            .expect("run directory has a final component"),
    );

    // Control: `other` is `---` and no ACL grants the identity anything. Pin
    // the run-directory permission refusal itself so an unrelated config error
    // cannot make this half pass vacuously. Depending on where the kernel denies
    // the walk, this is either the parent-admission error or the inspection
    // error for the run directory itself.
    let refused = generate(&fixture, &run_dir);
    let refused_stderr = String::from_utf8_lossy(&refused.stderr);
    assert_ne!(
        refused.status.code(),
        Some(0),
        "without the ACL, a 0770 root-owned parent must be refused\nstderr:\n{refused_stderr}"
    );
    assert!(
        refused_stderr.contains("SLURM run directory")
            && refused_stderr.contains(&expected_run_dir.display().to_string())
            && refused_stderr.contains("Permission denied"),
        "the control must be the run-directory permission refusal, not an unrelated failure:\n{refused_stderr}"
    );
    assert!(
        refused.stdout.is_empty(),
        "the ACL-denied control must not emit a script:\n{}",
        String::from_utf8_lossy(&refused.stdout)
    );

    let grant = format!("u:{uid}:rwx");
    let parent = fixture.parent.to_string_lossy().into_owned();
    let status = Command::new("setfacl")
        .args(["-m", grant.as_str(), parent.as_str()])
        .status()
        .expect("run setfacl");
    assert!(status.success(), "setfacl must grant the identity rwx");

    let allowed = generate(&fixture, &run_dir);
    let stderr = String::from_utf8_lossy(&allowed.stderr);
    let stdout = String::from_utf8_lossy(&allowed.stdout);
    assert_eq!(
        allowed.status.code(),
        Some(0),
        "a named-user ACL that grants rwx must be honoured — a mode-bit predicate \
         refuses this directory, and the launch step's mkdir succeeds in it\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("exec aiperf slurm run --launch"),
        "the generated script must still invoke the launch step:\n{stdout}"
    );
    eprintln!("named-user ACL refusal/admission control executed as root with setfacl");
}
