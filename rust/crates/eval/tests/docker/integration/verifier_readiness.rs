// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Original fresh-container verifier readiness proof.

use crate::docker_integration::harbor_inputs::verifier_readiness_environment;
use crate::execution::contracts::execution::{DockerRuntime, DockerStartRequest};
use crate::model::wire::execution_error::EvalExecutionError;
use aiperf_eval::docker::{
    DockerCliRuntime, command_authority_available,
    process_probe::{
        ContainerWorkspace, HostSecretProvider, create_planned_container,
        run_healthcheck_with_deadline,
    },
};
use std::{process::Command, time::Duration};

#[cfg(unix)]
#[test]
#[ignore = "requires Docker, static command authority and alpine:3.20"]
fn verifier_readiness_runs_on_a_fresh_container_without_agent_instructions() {
    assert!(command_authority_available());
    struct Cleanup(String);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::process::Command::new("docker")
                .args(["rm", "--force", &self.0])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        }
    }
    for (command, succeeds) in [("true", true), ("false", false)] {
        let environment = verifier_readiness_environment(Some(command));
        let clock = aiperf_core::clock::RealClock::new();
        let runtime = DockerCliRuntime::agent_environment_runtime(clock.clone());
        let workspace = tempfile::tempdir().unwrap();
        let name = format!(
            "aiperf-fresh-readiness-{}-verifier-default",
            uuid::Uuid::new_v4().simple()
        );
        let _cleanup = Cleanup(name.clone());
        create_planned_container(
            &runtime,
            &name,
            "alpine:3.20",
            ContainerWorkspace::at_workdir(workspace.path(), None),
            &environment,
            "none",
            None,
            Some(Duration::from_secs(10)),
        )
        .unwrap();
        let init = Command::new("docker")
            .args(["inspect", "--format", "{{.HostConfig.Init}}", &name])
            .output()
            .expect("inspect fresh verifier init");
        assert!(init.status.success(), "inspect init: {init:?}");
        assert_eq!(
            String::from_utf8(init.stdout).unwrap().trim(),
            "true",
            "Docker must enable its init shim"
        );
        runtime
            .start(&DockerStartRequest::new(&name).with_deadline(Duration::from_secs(10)))
            .unwrap();
        let init_process = Command::new("docker")
            .args(["exec", &name, "cat", "/proc/1/comm"])
            .output()
            .expect("observe fresh verifier PID 1");
        assert!(
            init_process.status.success(),
            "inspect PID 1: {init_process:?}"
        );
        assert_eq!(
            String::from_utf8(init_process.stdout).unwrap().trim(),
            "docker-init",
            "PID 1 must be Docker's init shim"
        );
        let result = run_healthcheck_with_deadline(
            clock,
            &runtime,
            &name,
            &environment,
            environment.workdir(),
            environment.healthcheck().unwrap(),
            "none",
            &HostSecretProvider,
            None,
        );
        if succeeds {
            result.expect("fresh verifier readiness must admit its staged immutable authority");
        } else {
            assert!(
                matches!(result, Err(EvalExecutionError::Unhealthy(_))),
                "{result:?}"
            );
        }
    }
}
