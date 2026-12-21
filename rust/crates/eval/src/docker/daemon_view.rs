// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test double for a Docker daemon that does not share this process's filesystem.
//!
//! A containerized or remote daemon resolves bind sources on its own
//! filesystem: only the subtree it shares with this process (an operator's
//! `AIPERF_EVAL_MATERIAL_ROOT`) is visible to it. The double reproduces the
//! real daemon's two behaviors for an invisible source: `--mount type=bind`
//! refuses the create with the daemon's diagnostic, while `--volume` silently
//! auto-creates an empty directory on the daemon side and lets the create
//! succeed against a divergent workspace.

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use super::{
    DockerBuildRequest, DockerCopyRequest, DockerCreateRequest, DockerExecRequest,
    DockerRemoveRequest, DockerRuntime, DockerStartRequest, EvalExecutionError,
};
use crate::model::wire::plan::ProviderCapabilities;

/// A daemon whose filesystem shares only `visible_root` with this process.
pub struct SeparateFilesystemDaemon {
    visible_root: PathBuf,
    /// `--volume` sources the daemon silently auto-created because it could not see them.
    pub auto_created: RefCell<Vec<PathBuf>>,
    /// Every create argv the daemon accepted.
    pub accepted: RefCell<Vec<Vec<String>>>,
}

impl SeparateFilesystemDaemon {
    /// A daemon sharing exactly `visible_root` (canonicalized) with this process.
    pub fn sharing(visible_root: &Path) -> Self {
        Self {
            visible_root: std::fs::canonicalize(visible_root).expect("daemon-visible root exists"),
            auto_created: RefCell::new(Vec::new()),
            accepted: RefCell::new(Vec::new()),
        }
    }

    fn sees(&self, source: &Path) -> bool {
        std::fs::canonicalize(source).is_ok_and(|source| source.starts_with(&self.visible_root))
    }

    /// Applies the daemon's create-time bind-source resolution to an argv.
    pub fn admit_create(&self, arguments: &[String]) -> Result<(), EvalExecutionError> {
        let mut auto_created = Vec::new();
        for pair in arguments.windows(2) {
            match pair[0].as_str() {
                "--volume" | "-v" => {
                    let source = pair[1].split(':').next().unwrap_or_default();
                    if !self.sees(Path::new(source)) {
                        auto_created.push(PathBuf::from(source));
                    }
                }
                "--mount" if pair[1].split(',').any(|field| field == "type=bind") => {
                    let source = pair[1]
                        .split(',')
                        .find_map(|field| field.strip_prefix("source="))
                        .expect("bind mount names a source");
                    if !self.sees(Path::new(source)) {
                        return Err(EvalExecutionError::ProcessFailure(format!(
                            "Error response from daemon: invalid \
                             mount config for type \"bind\": bind source path does not exist: \
                             {source}"
                        )));
                    }
                }
                _ => {}
            }
        }
        self.auto_created.borrow_mut().extend(auto_created);
        self.accepted.borrow_mut().push(arguments.to_vec());
        Ok(())
    }
}

impl DockerRuntime for SeparateFilesystemDaemon {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none().with_docker()
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        unreachable!("the daemon-view double models create only")
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.admit_create(request.public_arguments())
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }

    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        unreachable!("the daemon-view double models create only")
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        unreachable!("the daemon-view double models create only")
    }

    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
}
