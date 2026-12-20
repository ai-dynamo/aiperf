// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Exact Harbor input builders shared by the external provider proofs.

use std::fs;

pub(crate) fn verifier_readiness_environment(
    command: Option<&str>,
) -> crate::model::wire::plan::EnvironmentPlan {
    use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

    let root = tempfile::tempdir().unwrap();
    fs::create_dir(root.path().join("environment")).unwrap();
    fs::create_dir(root.path().join("tests")).unwrap();
    let healthcheck = command.map_or_else(String::new, |command| {
        format!(
            "[environment.healthcheck]\ncommand = [\"{command}\"]\ntimeout_sec = 2\nretries = 1\n"
        )
    });
    for (path, contents) in [
        (
            "task.toml",
            format!(
                "schema_version = \"1.0\"\n[environment]\nworkdir = \"/tmp\"\nnetwork = \"no-network\"\n{healthcheck}[verifier]\nenvironment_mode = \"separate\"\n"
            ),
        ),
        ("instruction.md", "Agent-only instruction.\n".to_owned()),
        ("environment/Dockerfile", "FROM alpine:3.20\n".to_owned()),
        ("tests/test.sh", "exit 0\n".to_owned()),
    ] {
        fs::write(root.path().join(path), contents).unwrap();
    }
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
        .unwrap();
    imported
        .package
        .execution_plan()
        .verifier()
        .environment()
        .clone()
}
