// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Open Lab live Docker evidence types and writable-workspace mode helpers.

use super::*;

#[cfg(unix)]
pub(super) fn set_path_mode(path: &Path, mode: u32) -> io::Result<()> {
    fs::set_permissions(path, fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
pub(super) fn set_path_mode(_: &Path, _: u32) -> io::Result<()> {
    Ok(())
}

/// Makes a fresh per-trial workspace writable across the host/container UID
/// boundary without exposing it to unrelated host principals.
///
/// The container's hardened users run with every capability dropped, so a
/// 0700 host-owned directory is unwritable even by uid 0 (no CAP_DAC_OVERRIDE).
/// A world-writable 0777 trial directory would instead let any co-tenant of
/// the host read or replace task contents. The trial directory itself stays
/// at 0700, with a single inner `work` directory at 0777 as
/// the only path bind-mounted into the container; the private parent stays
/// invisible to the container and to other local users.
#[cfg(unix)]
pub(super) fn prepare_writable_workspace(workspace: &Path) -> Result<(), EvalExecutionError> {
    set_path_mode(workspace, 0o700)
        .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
    let work = workspace.join("work");
    fs::create_dir(&work)
        .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
    set_path_mode(&work, 0o777)
        .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
    Ok(())
}

#[cfg(not(unix))]
pub(super) fn prepare_writable_workspace(_workspace: &Path) -> Result<(), EvalExecutionError> {
    Ok(())
}

/// Returns the container-visible path for a workspace prepared by
/// [`prepare_writable_workspace`]: the inner `work` directory on unix, the
/// workspace root itself elsewhere.
#[cfg(unix)]
pub(super) fn writable_workspace_root(workspace: &Path) -> PathBuf {
    workspace.join("work")
}

#[cfg(not(unix))]
pub(super) fn writable_workspace_root(workspace: &Path) -> PathBuf {
    workspace.to_path_buf()
}
