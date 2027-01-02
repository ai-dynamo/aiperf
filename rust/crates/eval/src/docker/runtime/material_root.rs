// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Trial materialization roots and invisible bind-source classification.

use std::path::{Path, PathBuf};

use crate::model::wire::execution_error::EvalExecutionError;

#[cfg(all(test, unix))]
#[path = "material_root_tests.rs"]
mod material_root_tests;

/// Environment override for the parent directory of per-trial material
/// directories (capture control plane, task workspaces, verifier staging).
///
/// Every trial directory is bind-mounted into daemon-managed containers
/// and the capture one carries the control socket, so the parent must
/// resolve to the same path on the Docker daemon host and be short enough
/// that the socket path under it fits the kernel's fixed Unix-address
/// buffer. A containerized or remote daemon makes a process-local TMPDIR
/// silently wrong; the override names a directory shared with the daemon.
pub const MATERIAL_ROOT_ENV: &str = "AIPERF_EVAL_MATERIAL_ROOT";

/// The Docker daemon's create-time refusal of a `--mount type=bind` source
/// it cannot resolve on its own filesystem.
const DAEMON_MISSING_BIND_SOURCE: &str = "bind source path does not exist";

/// Names the operator remedy when the daemon refused a create because a
/// bind source is not on its filesystem.
///
/// Every bind this crate stages uses `--mount type=bind`, which fails closed
/// on a source the daemon cannot see (a `--volume` source would instead be
/// silently auto-created empty and root-owned on the daemon host, running the
/// task against a divergent workspace). That refusal is the symptom of a
/// containerized or remote daemon that does not share this process's TMPDIR,
/// so it is reported as a materialization failure naming
/// [`MATERIAL_ROOT_ENV`] rather than as an opaque command failure. Any other
/// error passes through unchanged. Classification is diagnostic only: the
/// create has already failed closed either way.
pub fn classify_invisible_bind_source(error: EvalExecutionError) -> EvalExecutionError {
    match error {
        EvalExecutionError::ProcessFailure(reason)
            if reason.contains(DAEMON_MISSING_BIND_SOURCE) =>
        {
            EvalExecutionError::Materialization(format!(
                "a bind-mount source is not visible to the Docker daemon ({reason}); TMPDIR \
                 must resolve identically on the daemon host, or set {MATERIAL_ROOT_ENV} to an \
                 existing directory you own, with no group or other access, that the daemon \
                 shares at the same path (for example one under your home directory)"
            ))
        }
        error => error,
    }
}

/// The VM path under which Docker Desktop for Mac shares the macOS filesystem.
#[cfg(target_os = "macos")]
const DOCKER_DESKTOP_HOST_MOUNT: &str = "/host_mnt";

/// The host path behind a daemon-reported bind-mount `Source`.
///
/// Docker Desktop for Mac shares the macOS filesystem into its Linux VM under
/// `/host_mnt` and may report a bind source by that VM path. Host-side custody
/// checks that compare or re-read a source must use the macOS path it names,
/// or a `starts_with` containment check would silently miss every mount.
/// Other daemons, and every non-macOS host, report the source as given.
pub fn daemon_bind_source_host_path(reported: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    if let Ok(rest) = reported.strip_prefix(DOCKER_DESKTOP_HOST_MOUNT)
        && !rest.as_os_str().is_empty()
    {
        return Path::new("/").join(rest);
    }
    reported.to_owned()
}

/// Whether a daemon-reported bind `Source` names the host path `expected`.
pub fn daemon_bind_source_is(reported: Option<&str>, expected: &Path) -> bool {
    reported.is_some_and(|reported| daemon_bind_source_host_path(Path::new(reported)) == expected)
}

/// Creates a fresh private per-trial directory, under [`MATERIAL_ROOT_ENV`]
/// when set and under the process TMPDIR default otherwise.
pub fn trial_tempdir(prefix: &str) -> Result<tempfile::TempDir, EvalExecutionError> {
    trial_tempdir_in(material_root_override().as_deref(), prefix)
}

/// The operator-selected [`MATERIAL_ROOT_ENV`] root, if set.
#[cfg(unix)]
pub fn material_root_override() -> Option<PathBuf> {
    std::env::var_os(MATERIAL_ROOT_ENV).map(PathBuf::from)
}

/// The non-unix build has no bind-mount boundary to honor the override for;
/// keep the process default rather than accept a root whose ownership and
/// permissions cannot be validated here.
#[cfg(not(unix))]
pub fn material_root_override() -> Option<PathBuf> {
    None
}

/// [`trial_tempdir`] with the override root injected instead of read from
/// the process environment, so a caller can pin the root deterministically.
///
/// The directory is created under the root's symlink-free path. Every mount
/// check compares a daemon-reported bind `Source` with these paths, and
/// macOS's default TMPDIR (`/var/folders/…`) sits behind the `/var` →
/// `/private/var` symlink, which a VM-backed daemon may report resolved.
pub fn trial_tempdir_in(
    override_root: Option<&Path>,
    prefix: &str,
) -> Result<tempfile::TempDir, EvalExecutionError> {
    let root = match override_root {
        Some(root) => {
            validate_material_root(root)?;
            resolve_ancestors(root)
        }
        None => std::fs::canonicalize(tempfile::env::temp_dir()),
    }
    .map_err(|error| {
        EvalExecutionError::Materialization(format!("resolving the material root: {error}"))
    })?;
    tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in(root)
        .map_err(|error| EvalExecutionError::Materialization(error.to_string()))
}

/// `root` with only its ancestors resolved: the validated root itself is
/// never followed.
fn resolve_ancestors(root: &Path) -> std::io::Result<PathBuf> {
    match (root.parent(), root.file_name()) {
        (Some(parent), Some(name)) => Ok(std::fs::canonicalize(parent)?.join(name)),
        _ => std::fs::canonicalize(root),
    }
}

/// Fail-closed validation of the operator-selected material root: absolute,
/// existing, not a symlink (no-follow), owned by the effective user, and
/// inaccessible to group and other. Anything weaker would let another local
/// principal read trial CA keys or plant content the daemon bind-mounts
/// into trusted helpers.
#[cfg(unix)]
fn validate_material_root(root: &Path) -> Result<(), EvalExecutionError> {
    use std::os::unix::fs::MetadataExt;
    let invalid = |reason: &str| {
        EvalExecutionError::Materialization(format!(
            "{MATERIAL_ROOT_ENV} {reason}: {}",
            root.display()
        ))
    };
    if !root.is_absolute() {
        return Err(invalid("must be an absolute path"));
    }
    let metadata = root
        .symlink_metadata()
        .map_err(|_| invalid("must be an existing directory"))?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(invalid(
            "must be a real directory, not a symlink or other file",
        ));
    }
    // SAFETY: geteuid has no pointer arguments and does not mutate state.
    if metadata.uid() != unsafe { libc::geteuid() } {
        return Err(invalid("must be owned by the effective user"));
    }
    if metadata.mode() & 0o077 != 0 {
        return Err(invalid("must not be accessible to group or other"));
    }
    Ok(())
}

/// The non-unix build cannot prove ownership or permission boundaries, so an
/// operator-selected root is refused rather than trusted unvalidated. The
/// non-unix [`trial_tempdir`] never passes an override root; this variant
/// exists so a future caller fails closed instead of skipping validation.
#[cfg(not(unix))]
fn validate_material_root(root: &Path) -> Result<(), EvalExecutionError> {
    Err(EvalExecutionError::Materialization(format!(
        "{MATERIAL_ROOT_ENV} cannot be validated on this platform: {}",
        root.display()
    )))
}
