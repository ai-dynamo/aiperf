// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local and pinned-Git ordinary packages bound to the private-asset trial lifecycle.

use super::harbor::{BoundHarborTask, HarborTaskBindError};
use crate::execution::task::run_config::SandboxConfig;
use crate::source::import::ImportedTask;

/// Bind a retained package snapshot and its captured ordered Compose overlays.
/// No lock is fabricated: planning retains the actual import source/package digests.
pub fn bind(
    imported: &ImportedTask,
    sandbox: &SandboxConfig,
    overlays: Vec<crate::model::wire::task::topology::ComposeOverlay>,
) -> Result<BoundHarborTask, HarborTaskBindError> {
    let name = imported.task.id.as_str().replace('/', "_");
    let mut task = BoundHarborTask::bind_package(imported, &name, sandbox.workdir.as_deref())?;
    task.set_image_override(sandbox.image.clone());
    task.configure_compose(sandbox, overlays)?;
    Ok(task)
}

/// Bind through the authored-program admission: an explicit `[[steps]]`
/// package binds its first step and drives the remaining steps through the
/// shared trial lifecycle. Single-step packages bind exactly as [`bind`].
pub fn bind_program(
    imported: &ImportedTask,
    sandbox: &SandboxConfig,
    overlays: Vec<crate::model::wire::task::topology::ComposeOverlay>,
) -> Result<BoundHarborTask, HarborTaskBindError> {
    let name = imported.task.id.as_str().replace('/', "_");
    let mut task =
        BoundHarborTask::bind_package_program(imported, &name, sandbox.workdir.as_deref())?;
    task.set_image_override(sandbox.image.clone());
    task.configure_compose(sandbox, overlays)?;
    Ok(task)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

    #[test]
    fn agent_registrations_bind_without_selecting_an_agent_implementation() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("environment")).unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        std::fs::write(
            root.path().join("task.toml"),
            "schema_version = \"1.0\"\n[task]\nname = \"example/local\"\n[environment]\nworkdir = \"/testbed\"\nskills_dir = \"/skills\"\nmcp_servers = [{ name = 'docs', url = 'https://mcp.example/sse' }]\n",
        ).unwrap();
        std::fs::write(root.path().join("instruction.md"), "Write a result.").unwrap();
        std::fs::write(
            root.path().join("environment/Dockerfile"),
            "FROM alpine:3.20\n",
        )
        .unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        let imported_task = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
            .unwrap();
        let sandbox: SandboxConfig =
            serde_json::from_value(serde_json::json!({ "image": "alpine:3.20" })).unwrap();
        let task = bind(&imported_task, &sandbox, Vec::new()).unwrap();
        assert_eq!(task.inputs.skills_dir(), Some("/skills"));
        assert_eq!(task.inputs.mcp_servers().len(), 1);
    }

    fn imported(workdir: &str) -> (tempfile::TempDir, ImportedTask) {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("environment")).unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        std::fs::write(root.path().join("task.toml"), format!(
            "schema_version = \"1.0\"\n[task]\nname = \"example/local\"\n[environment]\nworkdir = {workdir:?}\n"
        )).unwrap();
        std::fs::write(root.path().join("instruction.md"), "Write a result.").unwrap();
        std::fs::write(
            root.path().join("environment/Dockerfile"),
            "FROM alpine:3.20\n",
        )
        .unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        let task = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
            .unwrap();
        (root, task)
    }

    #[test]
    fn command_agents_honor_workdirs_without_fabricating_lock_provenance() {
        let (root, imported) = imported("/work");
        let sandbox: SandboxConfig = serde_json::from_value(
            serde_json::json!({ "workdir": "/custom", "image": "alpine:3.20" }),
        )
        .unwrap();
        let mut task = bind(&imported, &sandbox, Vec::new()).unwrap();
        assert_eq!(task.manifest.workdir, "/custom");
        assert_eq!(task.manifest.name, "example_local");
        assert_eq!(task.manifest.source_digest, imported.report.source_digest);
        assert!(task.manifest.lock_sha256.is_empty());
        assert_eq!(task.inputs.image_override(), Some("alpine:3.20"));
        assert_eq!(task.inputs.installed_command(), ["aiperf-task-agent"]);
        task.bind_command_only();
        assert_eq!(
            task.inputs.endpoint(),
            &super::super::harbor::AgentEndpoint::CommandOnly
        );
        drop(root);
        let context = task.inputs.environment_context().unwrap();
        assert!(context.join("Dockerfile").is_file());
        assert!(!context.join("tests").exists());
    }

    #[test]
    fn authored_workdir_is_retained_for_native_and_external_execution() {
        let (_root, imported) = imported("/work");
        let sandbox: SandboxConfig = serde_json::from_value(serde_json::json!({})).unwrap();
        let task = bind(&imported, &sandbox, Vec::new()).unwrap();
        assert_eq!(task.manifest.workdir, "/work");
        assert!(!task.image_workdir_pending);
    }
}
