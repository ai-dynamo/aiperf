// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DinD-profile mechanism effects: the helper mount overlay, the pinned inner
//! helper exec hop and nested-generation observation parsing. Topology values
//! and the startup plan live in `crate::model::wire::task::topology`.

use std::collections::BTreeSet;

use crate::model::wire::plan::ComposeServiceName;
use crate::model::wire::task::runtime::{HelperMode, TaskRuntimeError};
use crate::model::wire::task::topology::{ComposeDocument, HELPER_COMPOSE_NAME, ServiceMount};

use crate::kubernetes::pod::{HELPER_DIRECTORY, HELPER_PATH};

/// Render the native helper mount overlay: the read-only helper directory is
/// bound into every authored service so the inner command-authority helper
/// exists before context resolution. This has no pinned Harbor counterpart;
/// it is applied last in the overlay order so no authored overlay can shadow
/// it (see `task_topology::HELPER_COMPOSE_NAME`).
pub(crate) fn helper_mount_overlay(services: &BTreeSet<ComposeServiceName>) -> ComposeDocument {
    let mut document = serde_json::Map::new();
    for service in services {
        document.insert(
            service.as_str().to_owned(),
            serde_json::json!({ "volumes": [format!("{HELPER_DIRECTORY}:{HELPER_DIRECTORY}:ro")] }),
        );
    }
    ComposeDocument {
        target: HELPER_COMPOSE_NAME.into(),
        bytes: serde_json::to_string_pretty(&serde_json::json!({ "services": document }))
            .unwrap_or_else(|_| "{}".into())
            .into_bytes(),
    }
}

/// Fixed profile-owned inner helper exec hop: `docker exec -i --user 0
/// <pinned container id> <helper> framed-v2`. The pinned container generation
/// is the exec target; a bare service name is never exec'd because it can
/// re-resolve to a replacement. A recreate is instead re-resolved through the
/// compose project+service labels and re-binds the pinned generation with the
/// transition journaled (Harbor parity). The helper starts root so it can
/// apply framed per-command uid/gid/cwd/env exactly, and authored material
/// only ever rides frames.
pub(crate) fn helper_exec_argv(container_id: &str) -> Vec<String> {
    vec![
        "docker".into(),
        "exec".into(),
        "-i".into(),
        "--user".into(),
        "0".into(),
        container_id.into(),
        HELPER_PATH.into(),
        HelperMode::CommandV2.argv().into(),
    ]
}

/// Read-only nested-container observation argv (`docker inspect` full JSON
/// document) run in the dind container. Fixed profile argv; the pinned
/// container generation is the only parameter.
pub(crate) fn inspect_container_argv(container_id: &str) -> Vec<String> {
    vec![
        "docker".into(),
        "inspect".into(),
        "--format".into(),
        "{{json .}}".into(),
        container_id.into(),
    ]
}

/// Observed nested-container incarnation fields used for post-activation
/// revalidation. Restart-following (Harbor by-name exec parity): an unchanged
/// container ID with an unchanged bind-mount set but a moved start time or
/// restart count is a followed restart — the caller re-binds the retained
/// activation to the new start generation and records the transition as
/// custody evidence. A stopped container mid-restart is not ready but is not
/// a new generation. A changed container ID is a recreate and is followed by
/// re-resolving the target through the nested daemon's compose project+service
/// labels (never a bare name lookup); a reference-level image change or a
/// changed mount set still fails closed, and a tag move (digest change) is
/// recorded in the recreate transition, never silent.
pub(crate) struct ContainerIncarnation {
    /// Observed `Id`.
    pub container_id: String,
    /// `State.Running`.
    pub is_running: bool,
    /// `State.StartedAt`.
    pub started_at: String,
    /// Top-level `RestartCount`.
    pub restart_count: u64,
    /// Observed bind mounts (`Mounts`, bind entries only); mounts are fixed
    /// at create, so a same-incarnation revalidation must observe exactly the
    /// mounts retained at activation.
    pub mounts: Vec<ServiceMount>,
    /// `Config.Image` reference; used by recreate re-resolution to refuse a
    /// reference-level image change.
    pub image: String,
    /// Resolved daemon image ID (top-level `Image`); a tag move changes it.
    pub image_id: String,
}

/// Parse a `docker inspect --format '{{json .}}'` document into the observed
/// incarnation; malformed evidence is a transport-level uncertainty for the
/// caller, never an accepted observation.
pub(crate) fn parse_container_incarnation(
    inspect_stdout: &[u8],
) -> Result<ContainerIncarnation, TaskRuntimeError> {
    let document: serde_json::Value =
        serde_json::from_slice(inspect_stdout).map_err(|_| TaskRuntimeError::Transport)?;
    let container_id = document
        .get("Id")
        .and_then(serde_json::Value::as_str)
        .ok_or(TaskRuntimeError::Transport)?;
    let state = document.get("State").ok_or(TaskRuntimeError::Transport)?;
    let is_running = state
        .get("Running")
        .and_then(serde_json::Value::as_bool)
        .ok_or(TaskRuntimeError::Transport)?;
    let started_at = state
        .get("StartedAt")
        .and_then(serde_json::Value::as_str)
        .ok_or(TaskRuntimeError::Transport)?;
    let restart_count = document
        .get("RestartCount")
        .and_then(serde_json::Value::as_u64)
        .ok_or(TaskRuntimeError::Transport)?;
    let mounts = crate::model::wire::task::topology::parse_service_bind_mounts(&document)
        .map_err(|_| TaskRuntimeError::Transport)?;
    let image = document
        .get("Config")
        .and_then(|config| config.get("Image"))
        .and_then(serde_json::Value::as_str)
        .ok_or(TaskRuntimeError::Transport)?;
    let image_id = document
        .get("Image")
        .and_then(serde_json::Value::as_str)
        .ok_or(TaskRuntimeError::Transport)?;
    Ok(ContainerIncarnation {
        container_id: container_id.to_owned(),
        is_running,
        started_at: started_at.to_owned(),
        restart_count,
        mounts,
        image: image.to_owned(),
        image_id: image_id.to_owned(),
    })
}

/// Re-resolution argv: list the project service's container ID inside the
/// nested daemon by compose project+service label, never a bare name lookup.
pub(crate) fn resolve_service_container_argv(project: &str, service: &str) -> Vec<String> {
    vec![
        "docker".into(),
        "ps".into(),
        "-aq".into(),
        "--no-trunc".into(),
        "--filter".into(),
        format!("label=com.docker.compose.project={project}"),
        "--filter".into(),
        format!("label=com.docker.compose.service={service}"),
    ]
}

/// Query all states of the exact retained predecessor, including stopped containers.
pub(crate) fn predecessor_container_argv(container_id: &str) -> Vec<String> {
    vec![
        "docker".into(),
        "ps".into(),
        "-aq".into(),
        "--no-trunc".into(),
        "--filter".into(),
        format!("id={container_id}"),
    ]
}

/// Only a successful empty all-state daemon listing establishes absence.
pub(crate) fn parse_predecessor_absence(
    stdout: &[u8],
    container_id: &str,
) -> Result<bool, TaskRuntimeError> {
    if stdout.is_empty() {
        return Ok(true);
    }
    if parse_resolved_container_id(stdout)? != container_id {
        return Err(TaskRuntimeError::Identity);
    }
    Ok(false)
}

/// Select one replacement without mistaking the exact retained predecessor for ambiguity.
pub(crate) fn parse_replacement_container_id(
    stdout: &[u8],
    predecessor: &str,
) -> Result<String, TaskRuntimeError> {
    let text = std::str::from_utf8(stdout).map_err(|_| TaskRuntimeError::Transport)?;
    let mut candidates = text
        .lines()
        .filter(|line| !line.is_empty() && *line != predecessor);
    let id = candidates.next().ok_or(TaskRuntimeError::Transport)?;
    if candidates.next().is_some() {
        return Err(TaskRuntimeError::Transport);
    }
    Ok(id.to_owned())
}

/// Parse a `docker ps -q`-style document: exactly one container ID line.
pub(crate) fn parse_resolved_container_id(stdout: &[u8]) -> Result<String, TaskRuntimeError> {
    let text = std::str::from_utf8(stdout).map_err(|_| TaskRuntimeError::Transport)?;
    let mut lines = text.lines().filter(|line| !line.is_empty());
    let id = lines.next().ok_or(TaskRuntimeError::Transport)?;
    if lines.next().is_some() {
        return Err(TaskRuntimeError::Transport);
    }
    Ok(id.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helper_overlay_mounts_every_authored_service_read_only() {
        let services = BTreeSet::from([
            ComposeServiceName::parse("main").unwrap(),
            ComposeServiceName::parse("db").unwrap(),
        ]);
        let document = helper_mount_overlay(&services);
        assert_eq!(document.target, HELPER_COMPOSE_NAME);
        let parsed: serde_json::Value = serde_json::from_slice(&document.bytes).unwrap();
        for service in ["main", "db"] {
            assert_eq!(
                parsed["services"][service]["volumes"][0],
                "/__aiperf_helper:/__aiperf_helper:ro"
            );
        }
    }

    #[test]
    fn inner_helper_exec_targets_the_pinned_container_generation() {
        let argv = helper_exec_argv(&"a".repeat(64));
        assert_eq!(
            argv,
            [
                "docker",
                "exec",
                "-i",
                "--user",
                "0",
                &"a".repeat(64),
                HELPER_PATH,
                "framed-v2"
            ]
        );
    }

    #[test]
    fn resolution_and_predecessor_queries_keep_full_ids_in_all_states() {
        assert_eq!(
            resolve_service_container_argv("project", "main"),
            [
                "docker",
                "ps",
                "-aq",
                "--no-trunc",
                "--filter",
                "label=com.docker.compose.project=project",
                "--filter",
                "label=com.docker.compose.service=main",
            ]
        );
        let id = "a".repeat(64);
        assert_eq!(
            predecessor_container_argv(&id),
            vec![
                "docker".into(),
                "ps".into(),
                "-aq".into(),
                "--no-trunc".into(),
                "--filter".into(),
                format!("id={id}")
            ]
        );
        assert_eq!(
            parse_resolved_container_id(format!("{id}\n").as_bytes()).unwrap(),
            id
        );
    }

    #[test]
    fn replacement_selection_excludes_only_the_exact_retained_predecessor() {
        let old = "a".repeat(64);
        let new = "b".repeat(64);
        for output in [
            format!("{old}\n{new}\n"),
            format!("{new}\n{old}\n"),
            format!("{new}\n"),
        ] {
            assert_eq!(
                parse_replacement_container_id(output.as_bytes(), &old).unwrap(),
                new
            );
        }
        for output in [
            String::new(),
            format!("{old}\n"),
            format!("{old}\n{new}\n{}\n", "c".repeat(64)),
        ] {
            assert!(parse_replacement_container_id(output.as_bytes(), &old).is_err());
        }
    }

    #[test]
    fn predecessor_absence_requires_an_unambiguous_all_state_listing() {
        let id = "a".repeat(64);
        assert!(parse_predecessor_absence(b"", &id).unwrap());
        assert!(!parse_predecessor_absence(format!("{id}\n").as_bytes(), &id).unwrap());
        for output in [
            "\n".to_owned(),
            format!("{}\n", "b".repeat(64)),
            format!("{}\n", "a".repeat(12)),
            format!("{id}\n{id}\n"),
            "not a container id".to_owned(),
        ] {
            assert!(parse_predecessor_absence(output.as_bytes(), &id).is_err());
        }
        assert!(parse_predecessor_absence(&[0xff], &id).is_err());
    }

    #[test]
    fn incarnation_parsing_requires_exact_daemon_fields() {
        let document = serde_json::json!({
            "Id": "a".repeat(64),
            "Image": "sha256:img",
            "RestartCount": 1,
            "Config": {"Image": "registry.example/main:latest"},
            "State": {"Running": false, "Status": "exited", "StartedAt": "2026-10-19T00:00:00Z"},
            "Mounts": [
                {"Type": "bind", "Source": "/__aiperf_helper", "Destination": "/__aiperf_helper", "RW": false}
            ]
        });
        let incarnation =
            parse_container_incarnation(serde_json::to_string(&document).unwrap().as_bytes())
                .unwrap();
        assert!(!incarnation.is_running);
        assert_eq!(incarnation.restart_count, 1);
        assert_eq!(incarnation.started_at, "2026-10-19T00:00:00Z");
        assert_eq!(
            incarnation.mounts,
            [crate::model::wire::task::topology::ServiceMount {
                source: "/__aiperf_helper".into(),
                destination: "/__aiperf_helper".into(),
                is_writable: false,
            }]
        );
        // Mount evidence is required and exact: never a silently empty set.
        let mut missing_mounts = serde_json::json!({
            "Id": "a".repeat(64),
            "Image": "sha256:img",
            "RestartCount": 1,
            "Config": {"Image": "registry.example/main:latest"},
            "State": {"Running": false, "Status": "exited", "StartedAt": "2026-10-19T00:00:00Z"}
        });
        assert!(
            parse_container_incarnation(serde_json::to_string(&missing_mounts).unwrap().as_bytes())
                .is_err()
        );
        missing_mounts["Mounts"] =
            serde_json::json!([{"Type": "bind", "Source": "/a", "Destination": "/x"}]);
        assert!(
            parse_container_incarnation(serde_json::to_string(&missing_mounts).unwrap().as_bytes())
                .is_err()
        );
        assert!(parse_container_incarnation(b"{}").is_err());
        assert!(parse_container_incarnation(b"not json").is_err());
    }
}
