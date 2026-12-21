// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded host-command pump label proof.

use crate::execution::contracts::BoundedDockerLabels;
use crate::model::wire::execution_error::EvalExecutionError;
use aiperf_core::clock::RealClock;
use aiperf_eval::bounded_docker_labels;
use aiperf_eval::docker::DockerCliRuntime;
use std::{process::Command, time::Duration};

#[cfg(unix)]
#[test]
fn bounded_call_pump_timeout_wears_the_timeout_label_not_the_boundary() {
    // A bounded in-container command that hits the pump deadline (a fixture
    // curl against a 301-redirect URL that never became a stream) must wear
    // the timeout class's own label, not the unqualified boundary label that
    // would read as a typed enforcement refusal. This drives the same
    // pump-plus-label unit the `docker`-programmed entry points delegate to,
    // so the wiring itself is pinned, not just `finish`.
    const LABELS: BoundedDockerLabels = bounded_docker_labels!("fixture bounded exec");
    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let mut command = Command::new("sh");
    command.args(["-c", "sleep 60"]);
    let error = runtime
        .bounded_command_for_probe(command, LABELS, Duration::from_millis(50), 1024, None)
        .expect_err("the pump deadline fails the bounded call");
    assert_eq!(
        error,
        EvalExecutionError::UnsupportedEnforcement("fixture bounded exec timed out")
    );
}

#[cfg(unix)]
#[test]
fn bounded_call_nonzero_exit_wears_the_nonzero_exit_label() {
    const LABELS: BoundedDockerLabels = bounded_docker_labels!("fixture bounded exec");
    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let mut command = Command::new("sh");
    command.args(["-c", "exit 3"]);
    let error = runtime
        .bounded_command_for_probe(command, LABELS, Duration::from_secs(10), 1024, None)
        .expect_err("a non-success exit fails the bounded call");
    assert_eq!(
        error,
        EvalExecutionError::UnsupportedEnforcement("fixture bounded exec exited nonzero")
    );
}

#[cfg(unix)]
#[test]
fn bounded_call_oversized_output_wears_the_output_bound_label() {
    const LABELS: BoundedDockerLabels = bounded_docker_labels!("fixture bounded exec");
    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let mut command = Command::new("sh");
    command.args(["-c", "head -c 2048 /dev/zero"]);
    let error = runtime
        .bounded_command_for_probe(command, LABELS, Duration::from_secs(10), 1024, None)
        .expect_err("output past the byte cap fails the bounded call");
    assert_eq!(
        error,
        EvalExecutionError::UnsupportedEnforcement(
            "fixture bounded exec exceeded its output bound"
        )
    );
}
