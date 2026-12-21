// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral leases for task-owned benchmark environments.

use std::{collections::BTreeMap, io::Read, time::Duration};

use super::{EnvName, EvalExecutionError, EvalExecutionPhase, SecretValue};
use crate::model::wire::plan::ComposeServiceName;

/// A command directed to one service without a shell boundary.
pub struct ServiceExecRequest<'a> {
    pub service: &'a ComposeServiceName,
    pub arguments: &'a [String],
    pub public_environment: BTreeMap<EnvName, String>,
    pub secret_environment: BTreeMap<EnvName, SecretValue>,
    pub phase: EvalExecutionPhase,
    pub user: Option<&'a str>,
    pub workdir: Option<&'a str>,
    pub deadline: Option<std::time::Duration>,
}

/// A bounded archive request directed to one task service.
pub struct ServiceArchiveRequest<'a> {
    pub service: &'a ComposeServiceName,
    pub source: &'a str,
    pub deadline: Duration,
    pub phase: EvalExecutionPhase,
}

/// A live, task-owned environment whose services can be used by benchmark phases.
pub trait TaskEnvironmentLease {
    fn main_service(&self) -> &ComposeServiceName;
    fn exec(&mut self, request: ServiceExecRequest<'_>) -> Result<(), EvalExecutionError>;
    fn exec_verifier(&mut self, _: ServiceExecRequest<'_>) -> Result<i32, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "status-preserving service verifier execution",
        ))
    }
    fn archive(
        &mut self,
        request: ServiceArchiveRequest<'_>,
    ) -> Result<Box<dyn Read>, EvalExecutionError>;
    fn copy_into(
        &mut self,
        service: &ComposeServiceName,
        source: &str,
        destination: &str,
    ) -> Result<(), EvalExecutionError>;
    /// Copies snapshot data while consuming the caller's phase deadline.
    fn copy_into_bounded(
        &mut self,
        service: &ComposeServiceName,
        source: &str,
        destination: &str,
        _: Duration,
    ) -> Result<(), EvalExecutionError> {
        self.copy_into(service, source, destination)
    }
    fn stop_main(&mut self, deadline: Duration) -> Result<(), EvalExecutionError>;
    fn main_image_id(&self) -> Result<&str, EvalExecutionError>;
    fn register_verifier_container(&mut self, name: &str);
    fn confirm_verifier_container_absent(&mut self, name: &str);
    fn teardown(&mut self) -> Result<(), EvalExecutionError>;
    /// Tears down after a terminal benchmark failure within the provider deadline.
    fn teardown_after_terminal_failure(
        &mut self,
        deadline: Duration,
    ) -> Result<(), EvalExecutionError>;
}
