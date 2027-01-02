// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Live-only network defaults preserve ordinary imported Harbor identity.

use crate::model::wire::plan::BenchmarkExecutionPlan;
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

fn imported(manifest: &str) -> crate::source::import::ImportedTask {
    imported_with_files(manifest, &[])
}

fn imported_with_files(
    manifest: &str,
    files: &[(&str, &str)],
) -> crate::source::import::ImportedTask {
    let root = tempfile::tempdir().unwrap();
    let task = root.path().join("live-plan-task");
    std::fs::create_dir_all(task.join("environment")).unwrap();
    std::fs::create_dir_all(task.join("tests")).unwrap();
    for (path, bytes) in [
        ("task.toml", manifest),
        ("instruction.md", "Edit the workspace."),
        ("environment/Dockerfile", "FROM scratch\n"),
        ("tests/test.sh", "exit 0\n"),
    ] {
        std::fs::write(task.join(path), bytes).unwrap();
    }
    for (path, bytes) in files {
        let path = task.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
    HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.to_string_lossy()).unwrap())
        .unwrap()
}

fn modes(plan: &BenchmarkExecutionPlan) -> [&'static str; 4] {
    [
        plan.environment().network(),
        plan.agent().network(),
        plan.verifier().environment().network(),
        plan.verifier().phase().network(),
    ]
    .map(|network| {
        if network.is_public() {
            "public_network"
        } else if network.is_no_network() {
            "no_network"
        } else {
            assert!(network.allowed_hosts().is_some());
            "allowlist_egress"
        }
    })
}

#[test]
fn live_defaults_and_explicit_networks_resolve_without_mutating_imported_identity() {
    for (manifest, expected) in [
        ("schema_version = \"1.0\"\n", ["public_network"; 4]),
        (
            "schema_version = \"1.0\"\n[environment]\nnetwork = \"public\"\n",
            ["public_network"; 4],
        ),
        (
            "schema_version = \"1.0\"\n[environment]\nnetwork_mode = \"public\"\n",
            ["public_network"; 4],
        ),
        (
            "schema_version = \"1.0\"\n[environment]\nallow_internet = true\n",
            ["public_network"; 4],
        ),
        (
            "schema_version = \"1.0\"\n[environment]\nallow_internet = false\n",
            ["no_network"; 4],
        ),
        (
            "schema_version = \"1.0\"\n[environment]\nnetwork = \"no-network\"\n[agent]\nnetwork = \"public\"\n",
            ["no_network", "public_network", "no_network", "no_network"],
        ),
        (
            "schema_version = \"1.0\"\n[environment]\nnetwork = \"no-network\"\n[verifier]\nenvironment_mode = \"separate\"\n[verifier.environment]\nworkdir = \"/work\"\n",
            [
                "no_network",
                "no_network",
                "public_network",
                "public_network",
            ],
        ),
        (
            "schema_version = \"1.0\"\n[environment]\nnetwork = \"public\"\n[verifier]\nenvironment_mode = \"separate\"\n[verifier.environment]\nnetwork_mode = \"public\"\n",
            ["public_network"; 4],
        ),
        (
            "schema_version = \"1.0\"\n[environment]\nnetwork = \"public\"\n[agent]\nnetwork = \"no-network\"\n[verifier]\nnetwork = \"no-network\"\n",
            [
                "public_network",
                "no_network",
                "public_network",
                "no_network",
            ],
        ),
        (
            "schema_version = \"1.0\"\n[environment]\nnetwork = \"allowlist\"\nallowed_hosts = [\"example.com\"]\n",
            ["allowlist_egress"; 4],
        ),
    ] {
        let task = imported(manifest);
        let before = task.clone();
        let live = task.package.live_execution_plan().unwrap();
        assert_eq!(modes(&live), expected, "{manifest}");
        assert_eq!(&live, task.package.execution_plan(), "{manifest}");
        assert_eq!(task, before);
        assert_eq!(task.package.source_bytes(), manifest.as_bytes());
        assert_eq!(live.agent(), live.steps()[0].agent());
        assert_eq!(live.verifier(), live.steps()[0].verifier());
        assert_eq!(live.artifacts(), task.package.execution_plan().artifacts());
        assert_eq!(
            live.environment().image_source(),
            task.package.execution_plan().environment().image_source()
        );
    }
}

#[test]
fn ordinary_default_public_and_shared_are_unchanged() {
    let task = imported("schema_version = \"1.0\"\n");
    assert_eq!(modes(task.package.execution_plan()), ["public_network"; 4]);
    let live = task.package.live_execution_plan().unwrap();
    assert_eq!(modes(&live), ["public_network"; 4]);
    assert_eq!(
        live.verifier().mode(),
        crate::model::wire::verifier::VerifierMode::Shared
    );
    assert_eq!(
        live.steps()[0].verifier().mode(),
        crate::model::wire::verifier::VerifierMode::Shared
    );
    assert!(live.artifacts().is_empty());
}

#[test]
fn separate_verifier_retains_topology_and_declared_inputs() {
    let task = imported(
        "schema_version = \"1.0\"\nartifacts = [\"/work/result.txt\"]\n[verifier]\nenvironment_mode = \"separate\"\n",
    );
    let live = task.package.live_execution_plan().unwrap();
    assert_eq!(
        live.verifier().mode(),
        crate::model::wire::verifier::VerifierMode::Separate
    );
    assert_eq!(
        live.steps()[0].verifier().mode(),
        crate::model::wire::verifier::VerifierMode::Separate
    );
    assert_eq!(live.artifacts(), task.package.execution_plan().artifacts());
    assert_eq!(live.steps()[0].verifier_test_root(), "tests");
}

#[test]
fn ordinary_result_carrier_does_not_authorize_empty_shared_evidence() {
    let mut execution = aiperf_eval::execution::contracts::LocalExecutionResult {
        artifacts: Vec::new(),
        reward: crate::model::wire::verifier::RewardDocument::parse(None, Some(b"0")).unwrap(),
        verifier: aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"verifier"),
        image_binding: None,
        shared_execution_receipt: None,
        verifier_output: None,
    };
    let trial = crate::model::core::TrialId::new("trial").unwrap();
    let rationale = aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"rationale");
    assert!(
        execution
            .initial_score(trial.clone(), "reward", rationale.clone())
            .is_err()
    );
    let artifact = aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"result");
    execution
        .artifacts
        .push(("result.txt".to_owned(), artifact.clone()));
    let score = execution.initial_score(trial, "reward", rationale).unwrap();
    assert_eq!(score.evidence, vec![artifact]);
    assert_eq!(score.value, 0.0);
}

#[test]
fn live_program_preserves_each_steps_networks_and_root_verifier_precedence() {
    for root_network in ["", "network = \"no-network\"\n"] {
        let manifest = format!(
            r#"schema_version = "1.0"
multi_step_reward_strategy = "mean"
[environment]
network = "no-network"
[agent]
network = "public"
[verifier]
environment_mode = "separate"
{root_network}
[[steps]]
name = "one"
[steps.agent]
network = "allowlist"
allowed_hosts = ["one.example"]
[steps.verifier.environment]
network = "public"
[[steps]]
name = "two"
[steps.agent]
network = "no-network"
[steps.verifier]
network = "allowlist"
allowed_hosts = ["two.example"]
[steps.verifier.environment]
network = "no-network"
"#
        );
        let task = imported_with_files(
            &manifest,
            &[
                ("steps/one/instruction.md", "first"),
                ("steps/two/instruction.md", "second"),
            ],
        );
        let before = task.clone();
        let live = task.package.live_execution_plan().unwrap();
        assert_eq!(&live, task.package.execution_plan());
        assert_eq!(live.steps().len(), 2);
        assert!(live.is_multi_step());
        let first = &live.steps()[0];
        let second = &live.steps()[1];
        assert_eq!(
            first.agent().network().allowed_hosts().unwrap(),
            &["one.example"]
        );
        assert!(first.verifier().environment().network().is_public());
        if root_network.is_empty() {
            assert!(first.verifier().phase().network().is_public());
        } else {
            assert!(first.verifier().phase().network().is_no_network());
        }
        assert!(second.agent().network().is_no_network());
        assert!(second.verifier().environment().network().is_no_network());
        assert_eq!(
            second.verifier().phase().network().allowed_hosts().unwrap(),
            &["two.example"]
        );
        assert_eq!(live.agent(), first.agent());
        assert_eq!(live.verifier(), first.verifier());
        assert_eq!(task.package.live_execution_plan().unwrap(), live);
        assert_eq!(task.package.source_bytes(), manifest.as_bytes());
        assert_eq!(task, before);
    }
}

#[test]
fn live_program_retains_authored_compose_topology() {
    let task = imported_with_files(
        "schema_version = \"1.0\"\n[environment]\nnetwork = \"public\"\n",
        &[(
            "environment/docker-compose.yaml",
            "services:\n  main:\n    image: alpine:3.20\n    command: [sleep, infinity]\n",
        )],
    );
    let before = task.clone();
    let live = task.package.live_execution_plan().unwrap();
    assert!(live.compose().is_some());
    assert_eq!(&live, task.package.execution_plan());
    assert_eq!(task, before);
}
