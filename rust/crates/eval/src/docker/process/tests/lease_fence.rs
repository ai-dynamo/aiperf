// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn shared_task_container_adapter_lease_never_remote_kills() {
    let dedicated = super::DockerCliAdapterLease {
        container_id: "dedicated".to_owned(),
        shared_task_container: false,
    };
    assert_eq!(
        dedicated.remote_kill_command(),
        Some(vec!["kill".to_owned(), "dedicated".to_owned()]),
        "dedicated adapter containers keep remote termination"
    );
    let shared = super::DockerCliAdapterLease {
        container_id: "shared-main".to_owned(),
        shared_task_container: true,
    };
    assert_eq!(
        shared.remote_kill_command(),
        None,
        "a shared task container is stopped only by the owning capture lease"
    );
}

#[test]
fn adapter_remote_termination_resolves_exact_labelled_container_id() {
    let project = ComposeProjectId::new("native-graph-environment").unwrap();
    let request = DockerAdapterSpawnerRequest::new("adapter-container", project.clone())
        .expect("fixture request is valid");
    let arguments = adapter_ownership_arguments(&request);

    assert!(
        arguments
            .windows(2)
            .any(|arguments| arguments == ["--filter", "name=^/adapter-container$"])
    );
    for (name, value) in project.ownership_labels() {
        assert!(
            arguments
                .windows(2)
                .any(|arguments| arguments == ["--filter", &format!("label={name}={value}")])
        );
    }

    let identifier = "a".repeat(64);
    assert_eq!(
        parse_owned_adapter_container_id(identifier.as_bytes())
            .expect("one exact labelled container is killable"),
        identifier
    );
    assert!(parse_owned_adapter_container_id(b"").is_err());
    assert!(parse_owned_adapter_container_id(b"not-a-container-id\n").is_err());
    assert!(
        parse_owned_adapter_container_id(format!("{identifier}\n{identifier}\n").as_bytes())
            .is_err()
    );
}

#[cfg(unix)]
#[test]
fn fenced_docker_client_is_reaped_by_handoff() {
    let child = Command::new("/bin/sh")
        .args(["-c", "exit 0"])
        .spawn()
        .expect("fixture Docker client starts");
    let reaper = reap_fenced_docker_client(child).expect("fence hands child to a reaper");
    let status = reaper
        .recv_timeout(Duration::from_secs(1))
        .expect("reaper publishes the child result")
        .expect("reaper waits for Docker client");
    assert!(status.success());
}

#[tokio::test]
async fn real_bounded_exec_completes_inside_an_entered_tokio_runtime() {
    let clock = crate::docker::frozen_clock::FrozenClock::new();
    let mut process = CompletedDockerExec;
    let mut remove = |_: &str, _: Duration| Ok(());
    let mut wait = ScriptedWait::new();

    let result = drive_docker_exec(
        clock,
        &mut process,
        "agent-container",
        EvalExecutionPhase::Agent,
        Duration::from_secs(1),
        &mut remove,
        &mut wait,
    );

    assert_eq!(result, Ok(()));
    assert!(wait.log.is_empty());
}
