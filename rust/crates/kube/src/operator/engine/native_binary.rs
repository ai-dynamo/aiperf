// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native `aiperf` execution binary resolution.
//!
//! The port of the Python AIPerf operator's native binary resolution. The operator is itself
//! the native `aiperf` binary, and it re-enters its own executable to run the
//! private in-cluster roles (`--kube-materialize-job`, `--kube-validate-job`,
//! and the sweep and eval equivalents). This module decides *which* executable
//! that is.
//!
//! # The rule that matters
//!
//! Resolution walks four tiers in precedence order, but a tier that produces
//! **any** candidate path owns the result: the candidate must exist and be
//! executable, and a failure there is raised immediately rather than silently
//! falling through to a lower-precedence tier. A tier that produces no
//! candidate at all — the environment variable is unset, the `PATH` lookup
//! finds no executable — is the expected "tier not configured" case, and lookup
//! continues.
//!
//! The distinction is deliberate. Falling through on a *bad* candidate would
//! mean an operator explicitly pointed at one binary quietly runs a different
//! one, and the private roles it spawns would be a different build from the
//! operator itself.

use std::{
    env,
    path::{Path, PathBuf},
};

/// The command name resolved on `PATH` and alongside the running executable.
///
/// Windows needs the extension: the `PATH` and alongside-executable tiers look
/// for a literal file name, and the wheel installs `aiperf.exe` there. The
/// oracle spells this `"aiperf.exe" if os.name == "nt" else "aiperf"`.
#[cfg(windows)]
const EXEC_COMMAND: &str = "aiperf.exe";
/// The command name resolved on `PATH` and alongside the running executable.
#[cfg(not(windows))]
const EXEC_COMMAND: &str = "aiperf";

/// The explicit-override environment variable.
const EXEC_ENV: &str = "AIPERF_EXEC_BIN";

/// No tier of [`resolve_native_binary`] yielded a usable binary.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct NativeBinaryNotFoundError(String);

impl NativeBinaryNotFoundError {
    /// The refusal text, for callers that embed it in a larger message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.0
    }
}

/// Resolve the native `aiperf` execution binary through the four tiers.
///
/// Precedence:
///
/// 1. `explicit` — an override the caller supplies directly, which is how the
///    operator passes the path it resolved once at startup.
/// 2. `AIPERF_EXEC_BIN`.
/// 3. `aiperf` resolved on `PATH`.
/// 4. `aiperf` alongside the running executable — the operator re-entering
///    itself. In the Python operator this tier was alongside
///    `sys.executable`; here it is alongside [`std::env::current_exe`], which
///    is the same idea for a process that *is* the native binary.
///
/// # Errors
///
/// Returns [`NativeBinaryNotFoundError`] when the selected tier's candidate is
/// not an executable file, or when every tier is unconfigured or unresolvable.
pub fn resolve_native_binary(
    explicit: Option<&Path>,
) -> Result<PathBuf, NativeBinaryNotFoundError> {
    if let Some(explicit) = explicit {
        return require_executable(explicit, "explicit override");
    }

    if let Some(value) = env::var_os(EXEC_ENV).filter(|value| !value.is_empty()) {
        return require_executable(Path::new(&value), &format!("${EXEC_ENV}"));
    }

    if let Some(discovered) = which(EXEC_COMMAND) {
        return require_executable(&discovered, "PATH lookup");
    }

    if let Some(parent) = env::current_exe()
        .ok()
        .and_then(|current| current.parent().map(Path::to_path_buf))
    {
        let alongside = parent.join(EXEC_COMMAND);
        if alongside.exists() {
            return require_executable(&alongside, "alongside the running executable");
        }
    }

    Err(NativeBinaryNotFoundError(format!(
        "could not resolve the native aiperf execution binary: no explicit override was \
         supplied, {EXEC_ENV} is unset, {EXEC_COMMAND:?} is not on PATH, and no \
         {EXEC_COMMAND:?} was found alongside the running executable. Install the aiperf \
         wheel (which puts {EXEC_COMMAND:?} on PATH), or set {EXEC_ENV}."
    )))
}

/// Validate one selected precedence tier. Never falls through on failure.
fn require_executable(candidate: &Path, tier: &str) -> Result<PathBuf, NativeBinaryNotFoundError> {
    // The oracle expands `~` before anything else
    // (`candidate.expanduser()`).
    // `Path::canonicalize` does NOT do that — it treats a leading `~` as a
    // literal directory name — so an `AIPERF_EXEC_BIN=~/bin/aiperf` that the
    // Python operator resolved would fail here without this step.
    let expanded = expand_user(candidate);
    let resolved = expanded
        .canonicalize()
        .map_err(|_| not_executable(tier, &expanded))?;
    if !resolved.is_file() || !is_executable(&resolved) {
        return Err(not_executable(tier, &resolved));
    }
    Ok(resolved)
}

/// Expand a leading `~` the way Python's `Path.expanduser()` does.
///
/// Only the bare `~` and `~/…` forms are expanded, from `HOME` on Unix and
/// `USERPROFILE` on Windows. Python additionally resolves `~user` through the
/// password database; that form is deliberately left untouched here — it fails
/// the executable check naming the tier, rather than silently resolving to some
/// other user's directory.
fn expand_user(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    let Some(rest) = text.strip_prefix('~') else {
        return path.to_path_buf();
    };
    if !rest.is_empty() && !rest.starts_with(['/', '\\']) {
        return path.to_path_buf();
    }
    let Some(home) = env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .filter(|value| !value.is_empty())
    else {
        return path.to_path_buf();
    };
    let mut expanded = PathBuf::from(home);
    let remainder = rest.trim_start_matches(['/', '\\']);
    if !remainder.is_empty() {
        expanded.push(remainder);
    }
    expanded
}

fn not_executable(tier: &str, resolved: &Path) -> NativeBinaryNotFoundError {
    NativeBinaryNotFoundError(format!(
        "{tier} selected {} as the native aiperf execution binary, but it does not exist or \
         is not executable; refusing to silently fall through to a lower-precedence tier",
        resolved.display()
    ))
}

/// Whether `path` is executable by this process.
///
/// This is the probe Python's `os.access(path, os.X_OK)` performs, not a
/// permission-bit test. Mode bits describe the file, not what this process can
/// do with it: a root-owned `0700` binary earlier on `PATH` carries an execute
/// bit yet an unprivileged operator cannot execute it, and a mode-bit check
/// would select it only to fail `EACCES` at spawn. `access(2)` accounts for the
/// caller's uid/gid and ACLs, but it does not enforce a `noexec` mount:
/// `MNT_NOEXEC` is checked in the `execve`/`open_exec` path, so a path on a
/// `noexec` mount can pass this probe and still fail at spawn. The caller still
/// establishes that the path is a regular file, and the selected path is
/// canonicalized before it is returned, so the spawn target is the resolved
/// file rather than a symlink that could be swapped after this check.
#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt as _;

    // A path with an interior NUL cannot name a file.
    let Ok(path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `path` is a NUL-terminated C string that outlives the call, and
    // `access` neither retains the pointer nor writes through it.
    unsafe { libc::access(path.as_ptr(), libc::X_OK) == 0 }
}

/// Whether `path` is executable by this process.
///
/// Windows has no execute bit; the extension is the signal, and the caller has
/// already established that the path is a file. `std::process::Command`
/// launches `.exe` images directly and `.bat`/`.cmd` scripts through the
/// command interpreter, so all three are executable here. This allowlist is
/// deliberately stricter than the retired oracle, whose `os.access(path,
/// os.X_OK)` only tests existence on Windows and so accepted `.ps1`,
/// extension-less, and any other existing file on the explicit and
/// `AIPERF_EXEC_BIN` tiers.
#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("exe")
                || extension.eq_ignore_ascii_case("bat")
                || extension.eq_ignore_ascii_case("cmd")
        })
}

/// The `PATH` lookup, without pulling in a process-listing dependency.
fn which(command: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    env::split_paths(&path)
        .map(|directory| directory.join(command))
        .find(|candidate| candidate.is_file() && is_executable(candidate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[cfg(unix)]
    fn make_executable(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = fs::metadata(path).expect("metadata").permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(path, permissions).expect("chmod");
    }

    #[test]
    fn an_explicit_override_wins() {
        let dir = tempfile::tempdir().expect("tempdir");
        let binary = dir.path().join("aiperf-custom");
        fs::write(&binary, b"#!/bin/sh\n").expect("write");
        #[cfg(unix)]
        make_executable(&binary);

        let resolved = resolve_native_binary(Some(&binary)).expect("resolve");
        assert_eq!(resolved, binary.canonicalize().expect("canonicalize"));
    }

    #[test]
    #[cfg(unix)]
    fn a_tilde_override_expands_from_home() {
        // The oracle's `expanduser()` made `AIPERF_EXEC_BIN=~/…` work;
        // `canonicalize` alone treats `~` as a literal directory name.
        let dir = tempfile::tempdir().expect("tempdir");
        let binary = dir.path().join("aiperf-tilde");
        fs::write(&binary, b"#!/bin/sh\n").expect("write");
        make_executable(&binary);

        let previous = env::var_os("HOME");
        // SAFETY: this test owns HOME for its duration and restores it.
        unsafe { env::set_var("HOME", dir.path()) };
        let result = resolve_native_binary(Some(Path::new("~/aiperf-tilde")));
        match previous {
            Some(value) => unsafe { env::set_var("HOME", value) },
            None => unsafe { env::remove_var("HOME") },
        }

        assert_eq!(
            result.expect("a `~` override must resolve"),
            binary.canonicalize().expect("canonicalize")
        );
    }

    #[test]
    fn a_bad_explicit_override_does_not_fall_through() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("does-not-exist");
        let error = resolve_native_binary(Some(&missing)).expect_err("must refuse");
        assert!(
            error.message().contains("explicit override"),
            "the refusal names the tier that failed: {}",
            error.message()
        );
        assert!(
            error
                .message()
                .contains("refusing to silently fall through"),
            "the refusal states the no-fall-through rule: {}",
            error.message()
        );
    }

    #[test]
    #[cfg(unix)]
    fn a_non_executable_explicit_override_does_not_fall_through() {
        let dir = tempfile::tempdir().expect("tempdir");
        let binary = dir.path().join("aiperf-not-executable");
        fs::write(&binary, b"not a program").expect("write");
        let error = resolve_native_binary(Some(&binary)).expect_err("must refuse");
        assert!(error.message().contains("explicit override"));
    }

    /// A mode-bit check accepts a file whose only execute bit belongs to a
    /// class this process is not in, so a root-owned `0700` binary earlier on
    /// `PATH` was selected and then failed `EACCES` at spawn. The probe must
    /// ask the kernel whether *this* process can execute the file.
    #[test]
    #[cfg(unix)]
    fn effective_access_rejects_a_mode_bit_the_process_cannot_use() {
        use std::os::unix::fs::PermissionsExt as _;

        // `access(2)` grants root an `X_OK` result whenever any execute bit is
        // set, so this distinction is only observable for an unprivileged
        // caller. CI runs unprivileged; a root host cannot express the case.
        // SAFETY: `geteuid` has no preconditions.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let binary = dir.path().join("aiperf-group-execute-only");
        fs::write(&binary, b"#!/bin/sh\n").expect("write");
        // Group execute only: the mode carries an execute bit, but the owner
        // class applies to this process and grants no execute permission.
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o010)).expect("chmod");
        assert!(
            !is_executable(&binary),
            "a mode bit this process cannot use must not read as executable"
        );

        // The same file with owner execute is executable by its owner, so the
        // check is not rejecting every mode that is not world-executable.
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o100)).expect("chmod");
        assert!(is_executable(&binary));
    }

    #[test]
    #[cfg(not(unix))]
    fn windows_script_extensions_are_executable() {
        for name in ["aiperf.exe", "aiperf.bat", "aiperf.cmd", "AIPERF.CMD"] {
            assert!(is_executable(Path::new(name)), "{name} must be executable");
        }
        assert!(!is_executable(Path::new("aiperf.ps1")));
    }

    #[test]
    fn an_empty_override_is_treated_as_absent() {
        // An empty `AIPERF_EXEC_BIN` must not select the current directory.
        let previous = env::var_os(EXEC_ENV);
        // SAFETY: this test owns the variable for its duration and restores it.
        unsafe { env::set_var(EXEC_ENV, "") };
        let result = resolve_native_binary(None);
        match previous {
            Some(value) => unsafe { env::set_var(EXEC_ENV, value) },
            None => unsafe { env::remove_var(EXEC_ENV) },
        }
        // The outcome depends on the test host's PATH; what matters is that an
        // empty value never produced an empty-path candidate.
        if let Err(error) = result {
            assert!(!error.message().contains("selected"));
        }
    }

    #[test]
    fn which_finds_a_command_on_the_path() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::which_finds_a_command_on_the_path"),
            &[],
        ) {
            return;
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let binary = dir.path().join(EXEC_COMMAND);
        fs::write(&binary, b"#!/bin/sh\n").expect("write");
        #[cfg(unix)]
        make_executable(&binary);

        let previous = env::var_os("PATH");
        let joined = env::join_paths(
            std::iter::once(dir.path().to_owned())
                .chain(env::split_paths(&previous.clone().unwrap_or_default())),
        )
        .expect("join paths");
        // SAFETY: this test runs in its own child process and restores PATH.
        unsafe { env::set_var("PATH", &joined) };
        let found = which(EXEC_COMMAND);
        match previous {
            Some(value) => unsafe { env::set_var("PATH", value) },
            None => unsafe { env::remove_var("PATH") },
        }
        assert_eq!(found, Some(binary));
    }

    #[test]
    #[cfg(unix)]
    fn path_lookup_skips_a_non_executable_shadow() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::path_lookup_skips_a_non_executable_shadow"
            ),
            &[(EXEC_ENV, None)],
        ) {
            return;
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let first = dir.path().join("first");
        let second = dir.path().join("second");
        fs::create_dir(&first).expect("first PATH directory");
        fs::create_dir(&second).expect("second PATH directory");
        let shadow = first.join(EXEC_COMMAND);
        fs::write(&shadow, b"not executable").expect("write non-executable shadow");
        let executable = second.join(EXEC_COMMAND);
        fs::write(&executable, b"#!/bin/sh\n").expect("write executable");
        make_executable(&executable);

        let joined = env::join_paths([&first, &second]).expect("join paths");
        // SAFETY: this test runs in its own child process and spawns no further
        // processes after replacing PATH with the two fixture directories.
        unsafe { env::set_var("PATH", joined) };
        let resolved = resolve_native_binary(None).expect("later PATH executable must resolve");
        assert_eq!(
            resolved,
            executable.canonicalize().expect("canonicalize executable")
        );
    }

    /// An earlier `PATH` directory holds a shadow whose
    /// mode carries an execute bit this process cannot use. The lookup must
    /// skip it and resolve the later executable instead of selecting a binary
    /// that would fail `EACCES` at spawn.
    #[test]
    #[cfg(unix)]
    fn path_lookup_skips_a_shadow_this_process_cannot_execute() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::path_lookup_skips_a_shadow_this_process_cannot_execute"
            ),
            &[(EXEC_ENV, None)],
        ) {
            return;
        }
        // See `effective_access_rejects_a_mode_bit_the_process_cannot_use`:
        // root's `X_OK` result does not distinguish the classes.
        // SAFETY: `geteuid` has no preconditions.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }

        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().expect("tempdir");
        let first = dir.path().join("first");
        let second = dir.path().join("second");
        fs::create_dir(&first).expect("first PATH directory");
        fs::create_dir(&second).expect("second PATH directory");
        let shadow = first.join(EXEC_COMMAND);
        fs::write(&shadow, b"#!/bin/sh\n").expect("write shadow");
        // Group execute only, so the owner class denies this process.
        fs::set_permissions(&shadow, fs::Permissions::from_mode(0o010)).expect("chmod shadow");
        let executable = second.join(EXEC_COMMAND);
        fs::write(&executable, b"#!/bin/sh\n").expect("write executable");
        make_executable(&executable);

        let joined = env::join_paths([&first, &second]).expect("join paths");
        // SAFETY: this test runs in its own child process and spawns no further
        // processes after replacing PATH with the two fixture directories.
        unsafe { env::set_var("PATH", joined) };
        let resolved = resolve_native_binary(None).expect("later PATH executable must resolve");
        assert_eq!(
            resolved,
            executable.canonicalize().expect("canonicalize executable")
        );
    }

    #[test]
    fn which_returns_none_for_an_unknown_command() {
        assert!(which("aiperf-command-that-does-not-exist-0123456789").is_none());
    }
}
