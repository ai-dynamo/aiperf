// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical `eval run` refuses the original phase-canary network shapes before
//! model or Docker effects. These refusals do not claim canonical
//! phase-transition support.
//!
//! The module is linux-scoped because its proof helpers (`locked_dataset`,
//! `source_tree`) are linux-gated imports from the ordinary-live Docker
//! module, not because this refusal path itself needs a Docker daemon.

#![cfg(target_os = "linux")]

use std::{fs, os::unix::fs::PermissionsExt, path::Path};

use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use aiperf_mock_server::MockServerConfig;

use super::test_harbor_ordinary_live_docker::{
    chat_bodies, locked_dataset, source_tree, write_config,
};
use crate::common::AIPerfHarness;

#[tokio::test]
async fn ordinary_live_public_to_no_network_is_refused_before_model_or_docker() {
    assert_phase_refused("network = \"no-network\"").await;
}

#[tokio::test]
async fn ordinary_live_public_to_allowlist_is_refused_before_model_or_docker() {
    assert_phase_refused("network = \"allowlist\"\nallowed_hosts = [\"proof.ovh.net\"]").await;
}

async fn assert_phase_refused(verifier_network: &str) {
    let root = tempfile::tempdir().unwrap();
    let task = root.path().join("phase canary task");
    write_task(&task, verifier_network);
    let before = source_tree(&task);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.to_string_lossy()).unwrap())
        .unwrap();
    let plan = imported.package.execution_plan();
    assert!(plan.environment().network().is_no_network());
    assert!(plan.agent().network().is_public());
    assert!(plan.verifier().environment().network().is_no_network());
    if verifier_network.contains("allowlist") {
        assert_eq!(
            plan.verifier().phase().network().allowed_hosts().unwrap(),
            ["proof.ovh.net"]
        );
    } else {
        assert!(plan.verifier().phase().network().is_no_network());
    }

    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 1,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let dataset = locked_dataset(&harness, root.path(), &task);
    let config = write_config(
        root.path(),
        dataset,
        &harness.mock.url,
        "in_place",
        3,
        60.0,
        10.0,
    );
    let config_before = fs::read(&config).unwrap();
    let run = root.path().join("run");
    let bin = root.path().join("bin");
    fs::create_dir(&bin).unwrap();
    let marker = root.path().join("docker-called");
    let docker = bin.join("docker");
    fs::write(
        &docker,
        "#!/bin/sh\nprintf called > \"$CANARY_DOCKER_MARKER\"\nexit 97\n",
    )
    .unwrap();
    fs::set_permissions(&docker, fs::Permissions::from_mode(0o755)).unwrap();
    let path = format!(
        "{}:{}",
        bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    // Positive control: the PATH shim really executes and its marker can make
    // the later absence assertion fail. Clear only our calibrated marker.
    let control = std::process::Command::new("docker")
        .env("PATH", &path)
        .env("CANARY_DOCKER_MARKER", &marker)
        .status()
        .unwrap();
    assert_eq!(control.code(), Some(97));
    assert_eq!(fs::read(&marker).unwrap(), b"called");
    fs::remove_file(&marker).unwrap();
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run.display()),
        &[
            ("PATH", &path),
            ("CANARY_DOCKER_MARKER", marker.to_str().unwrap()),
        ],
    );
    assert!(!result.success());
    assert!(result.stdout.is_empty(), "{}", result.stdout);
    assert!(
        result.stderr.contains(
            "`allowlist` networks and in-container phase network transitions are not supported"
        ) && result.stderr.contains("`public` and `no-network`"),
        "{}",
        result.stderr
    );
    assert!(!run.exists(), "refusal must precede run publication");
    assert!(!marker.exists(), "refusal must precede Docker invocation");
    assert!(
        chat_bodies(&harness).is_empty(),
        "refusal must precede model dispatch"
    );
    assert_eq!(source_tree(&task), before);
    assert_eq!(fs::read(&config).unwrap(), config_before);
}

fn write_task(task: &Path, verifier_network: &str) {
    fs::create_dir_all(task.join("environment")).unwrap();
    fs::create_dir(task.join("tests")).unwrap();
    fs::write(
        task.join("task.toml"),
        format!(
            r#"schema_version = "1.0"
[task]
name = "synthetic/ordinary-live-phase-canary"
[environment]
workdir = "/testbed"
network = "no-network"
[agent]
network = "public"
timeout_sec = 60.0
[verifier]
{verifier_network}
environment_mode = "shared"
timeout_sec = 30.0
"#
        ),
    )
    .unwrap();
    fs::write(
        task.join("instruction.md"),
        "Synthetic network admission canary.",
    )
    .unwrap();
    // Deliberately unusable: admission must never build this image or run the hook.
    fs::write(
        task.join("environment/Dockerfile"),
        "FROM invalid.invalid/must-not-build\n",
    )
    .unwrap();
    fs::write(task.join("tests/test.sh"), "#!/bin/sh\nexit 97\n").unwrap();
}
