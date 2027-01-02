// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed Docker verifier bridge on platforms without Unix process groups and pipes.

#[cfg(not(windows))]
use std::io;
use std::{process::Child, rc::Rc, thread, time::Duration};

use aiperf_core::clock::Clock;

use super::{DockerExecOutput, DockerExecRequest, EvalExecutionError};

const POLL: Duration = Duration::from_millis(10);
const SHUTDOWN_GRACE: Duration = Duration::from_secs(2);
pub(super) const PROVIDER_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);

pub(super) fn execute(
    _: Rc<dyn Clock>,
    _: &DockerExecRequest,
    _: bool,
) -> Result<DockerExecOutput, EvalExecutionError> {
    Err(EvalExecutionError::UnsupportedEnforcement(
        "bounded Docker CLI verifier bridge requires Unix process groups and pipes",
    ))
}

pub(super) fn execute_retained(
    _: Rc<dyn Clock>,
    _: &DockerExecRequest,
) -> Result<(i32, super::RetainedVerifierOutput), EvalExecutionError> {
    Err(EvalExecutionError::UnsupportedEnforcement(
        "bounded Docker CLI verifier bridge requires Unix process groups and pipes",
    ))
}

#[cfg(not(windows))]
pub(super) fn set_nonblocking<T>(_: &T) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "bounded Docker CLI pipes require Unix",
    ))
}

pub(super) fn stop_docker_child_group(child: &mut Child) {
    let _ = child.kill();
}

pub(super) fn reap_docker_child(clock: &Rc<dyn Clock>, child: &mut Child) -> bool {
    let shutdown_deadline = clock
        .now_ns()
        .saturating_add(SHUTDOWN_GRACE.as_nanos() as i64);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) if clock.now_ns() < shutdown_deadline => thread::sleep(POLL),
            _ => return false,
        }
    }
}
