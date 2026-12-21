// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retained Open Lab suite acquisition and immutable task lookup.

use std::{path::Path, str};

use crate::source::import::{AcquiredSource, acquire_source_tree};

use super::{
    OpenLabOverlaySuiteV1, OpenLabOverlayTaskV1, OpenLabPreflightError, OpenLabPreflightV1,
    OpenLabSuiteError,
};

const OVERLAY_MANIFEST_PATH: &str = "overlay.toml";
const MAX_DESCRIPTOR_BYTES: usize = 1024 * 1024;

/// An Open Lab suite whose complete source tree was captured before parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcquiredOpenLabSuiteV1 {
    suite: OpenLabOverlaySuiteV1,
    source: AcquiredSource,
}

impl AcquiredOpenLabSuiteV1 {
    /// Captures an Open Lab root and parses the retained `overlay.toml` descriptor.
    pub fn from_root(root: &Path) -> Result<Self, OpenLabSuiteError> {
        let source = acquire_source_tree(root, OVERLAY_MANIFEST_PATH)
            .map_err(|error| OpenLabSuiteError::Acquisition(error.to_string()))?;
        Self::from_source(source)
    }

    /// Parses the retained descriptor from an already-acquired source and validates its references.
    pub fn from_source(source: AcquiredSource) -> Result<Self, OpenLabSuiteError> {
        let suite = OpenLabOverlaySuiteV1::parse_toml(Self::descriptor(&source)?)?;
        let acquired = Self { suite, source };
        acquired.validate_references()?;
        Ok(acquired)
    }

    pub fn descriptor(source: &AcquiredSource) -> Result<&str, OpenLabSuiteError> {
        let descriptor = source.read(OVERLAY_MANIFEST_PATH).map_err(|error| {
            OpenLabSuiteError::Acquisition(format!("missing {OVERLAY_MANIFEST_PATH}: {error}"))
        })?;
        if descriptor.len() > MAX_DESCRIPTOR_BYTES {
            return Err(OpenLabSuiteError::Acquisition(format!(
                "{OVERLAY_MANIFEST_PATH} exceeds {MAX_DESCRIPTOR_BYTES} bytes"
            )));
        }
        str::from_utf8(descriptor).map_err(|_| {
            OpenLabSuiteError::Acquisition(format!("{OVERLAY_MANIFEST_PATH} is not UTF-8"))
        })
    }

    /// Returns the immutable parsed suite descriptor.
    pub const fn suite(&self) -> &OpenLabOverlaySuiteV1 {
        &self.suite
    }

    /// Identity of the complete captured overlay, including retained task assets.
    pub fn source_digest(&self) -> crate::execution::openlab::ArtifactDigest {
        self.source.source_digest()
    }

    /// Returns exact retained bytes for one safe source-root-relative file.
    pub fn read(&self, relative_path: &str) -> Result<&[u8], OpenLabSuiteError> {
        self.source
            .read(relative_path)
            .map_err(|error| OpenLabSuiteError::Acquisition(error.to_string()))
    }

    /// Materializes the complete retained snapshot without reopening the acquired source root.
    ///
    /// Callers supply an empty destination owned by the execution boundary. Replay may only
    /// consume this materialized snapshot, never the mutable source path passed to acquisition.
    pub fn materialize_into(&self, destination: &Path) -> Result<(), OpenLabSuiteError> {
        self.source
            .materialize_into(destination)
            .map_err(|error| OpenLabSuiteError::Acquisition(error.to_string()))
    }

    /// Finds one immutable suite task by stable suite-local identity.
    pub fn task(&self, task_id: &str) -> Option<&OpenLabOverlayTaskV1> {
        self.suite.tasks.iter().find(|task| task.id == task_id)
    }

    /// Performs task-local environment refusal checks before model or sandbox effects.
    pub fn preflight_task(
        &self,
        task_id: &str,
    ) -> Result<OpenLabPreflightV1, OpenLabPreflightError> {
        let task = self
            .task(task_id)
            .ok_or_else(|| OpenLabPreflightError::UnknownTask(task_id.to_owned()))?;
        OpenLabPreflightV1::for_task(task)
    }

    fn validate_references(&self) -> Result<(), OpenLabSuiteError> {
        for task in &self.suite.tasks {
            for (field, reference) in [
                ("recording", task.recording.as_str()),
                ("harbor_package", task.harbor_package.as_str()),
                ("environment.workspace", task.environment.workspace.as_str()),
            ] {
                if !self.source.contains_path(reference) {
                    return Err(OpenLabSuiteError::Acquisition(format!(
                        "task {:?} {field} is missing from retained source: {reference:?}",
                        task.id
                    )));
                }
            }
            if let Some(verifier) = &task.verifier
                && !self.source.contains_path(&verifier.path)
            {
                return Err(OpenLabSuiteError::Acquisition(format!(
                    "task {:?} verifier.path is missing from retained source: {:?}",
                    task.id, verifier.path
                )));
            }
        }
        Ok(())
    }
}
