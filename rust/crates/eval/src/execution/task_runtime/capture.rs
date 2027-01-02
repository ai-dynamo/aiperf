// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Capture availability is distinct from command/resource authority failure.

use crate::model::wire::task::runtime::TaskRuntimeError;

/// Actual optional capture unavailability never invents successful bytes or
/// changes a genuine Agent disposition. Authority/integrity faults remain hard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskCaptureError {
    /// Actual original runtime, framing, identity or boundary failure.
    Runtime(TaskRuntimeError),
    /// Proven local capture-resource IO failure, not cleanup uncertainty.
    Unavailable,
}
impl TaskCaptureError {
    pub(super) fn from_io(error: &std::io::Error) -> Self {
        if aiperf_core::fsio::artifact_file::is_resource_unavailable(error) {
            Self::Unavailable
        } else {
            Self::Runtime(TaskRuntimeError::Transport)
        }
    }

    // Mandatory Harness/artifact callers cannot claim a capture they lack.
    pub(super) fn into_runtime(self) -> TaskRuntimeError {
        match self {
            Self::Runtime(error) => error,
            Self::Unavailable => TaskRuntimeError::Transport,
        }
    }
}
/// Create raw capture storage without a discoverable filesystem name before any
/// private bytes are written. tempfile's Unix fallback ignores unlink failure,
/// so successful allocation alone is not anonymity evidence.
pub(super) fn anonymous_file() -> Result<std::fs::File, TaskCaptureError> {
    let file = tempfile::tempfile().map_err(|error| TaskCaptureError::from_io(&error))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let metadata = file
            .metadata()
            .map_err(|error| TaskCaptureError::from_io(&error))?;
        if !metadata.is_file() || metadata.nlink() != 0 {
            return Err(TaskRuntimeError::Admission.into());
        }
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|error| TaskCaptureError::from_io(&error))?;
        Ok(file)
    }
    #[cfg(not(unix))]
    {
        drop(file);
        Err(TaskRuntimeError::Unsupported.into())
    }
}

impl From<TaskRuntimeError> for TaskCaptureError {
    fn from(error: TaskRuntimeError) -> Self {
        Self::Runtime(error)
    }
}
impl std::fmt::Display for TaskCaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Runtime(error) => write!(f, "task capture: {error}"),
            Self::Unavailable => f.write_str("optional task capture resource unavailable"),
        }
    }
}
impl std::error::Error for TaskCaptureError {}
