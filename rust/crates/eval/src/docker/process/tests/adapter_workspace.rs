// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn adapter_spawner_requests_default_to_dedicated_containers() {
    let request =
        DockerAdapterSpawnerRequest::new("task-container", ComposeProjectId::new("p").unwrap())
            .expect("adapter spawner request");
    assert!(
        !request.shares_task_container(),
        "dedicated remains the default"
    );
    assert!(
        request
            .with_shared_task_container(true)
            .shares_task_container()
    );
}

#[cfg(unix)]
#[test]
fn writable_workspace_keeps_the_attempt_root_private_and_exposes_only_an_inner_work_dir() {
    use std::os::unix::fs::PermissionsExt;
    let workspace = tempfile::tempdir().expect("workspace fixture");
    prepare_writable_workspace(workspace.path()).expect("prepare workspace");
    let root_mode = fs::metadata(workspace.path())
        .expect("workspace root")
        .permissions()
        .mode();
    let work = writable_workspace_root(workspace.path());
    let work_mode = fs::metadata(&work)
        .expect("inner work directory")
        .permissions()
        .mode();
    // The trial root stays private to the owner: a co-tenant cannot list
    // or traverse into the task's contents.
    assert_eq!(root_mode & 0o777, 0o700);
    // Only the inner work directory is world-writable for the container's
    // capability-dropped uid 0.
    assert_eq!(work_mode & 0o777, 0o777);
    assert_eq!(work, workspace.path().join("work"));
}
