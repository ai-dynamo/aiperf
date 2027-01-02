// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Offline documentation examples: parse the actual generator's eight outputs.
//! Synthetic input bytes below establish schema/hash mechanics only, never real
//! published images, valid task acquisition, helper execution or cluster readiness.

#![cfg(unix)]

use std::path::Path;
use std::process::Command;

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::capture::run_config::{EvalRunConfig, SandboxBackend};
use aiperf_eval::model::wire::budget::BudgetPolicy;
use aiperf_eval::model::wire::image::RegistryImageIdentity;
use aiperf_eval::model::wire::image::verify_registry_metadata;
use aiperf_eval::model::wire::policy::VerifyMode;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn generate(
    directory: &Path,
    task: &str,
    task_manifest: &str,
    helper_manifest: &str,
    output: &str,
) -> std::process::Output {
    let generator = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/rust/accuracy/examples/foreground-eval/configure.py");
    Command::new("python3")
        .env_clear()
        .arg("-I")
        .arg(generator)
        .current_dir(directory)
        .args(["--lock", "lock.json", "--repositories", "repositories.json"])
        .args([
            "--task-image",
            task,
            "registry.example/eval/task",
            task_manifest,
            "config.json",
            "--helper-image",
            "registry.example/eval/helper",
            helper_manifest,
            "config.json",
            "--helper-binary",
            "helper",
            "--context",
            "explicit-schema-fixture",
            "--namespace",
            "eval-schema-fixture",
            "--url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "schema-fixture",
            "--max-source-bytes",
            "1048576",
            "--max-source-entries",
            "100",
            "--output",
            output,
        ])
        .output()
        .unwrap()
}

fn write_json(path: &Path, value: &Value) {
    std::fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

#[test]
fn foreground_guide_generator_outputs_strict_task_and_suite_configs() {
    let root = tempfile::tempdir().unwrap();
    let directory = root.path();
    let config_bytes = br#"{"os":"linux","architecture":"amd64","config":{}}"#;
    let manifest = json!({
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {
            "mediaType": "application/vnd.oci.image.config.v1+json",
            "digest": format!("sha256:{:x}", Sha256::digest(config_bytes)),
            "size": config_bytes.len()
        },
        "layers": []
    });
    std::fs::write(directory.join("config.json"), config_bytes).unwrap();
    write_json(&directory.join("manifest.json"), &manifest);
    // Not an executable task lock: only the generator's input projection is
    // exercised. Native acquisition must independently validate the full lock.
    let source = ArtifactDigest::from_bytes(b"synthetic source");
    let package = ArtifactDigest::from_bytes(b"synthetic normalized package");
    write_json(
        &directory.join("lock.json"),
        &json!({
            "schema": "harbor-dataset-lock-v1",
            "members": [{
                "name": "schema-fixture",
                "source_digest": source,
                "normalized_package_digest": package
            }]
        }),
    );
    write_json(&directory.join("repositories.json"), &json!({}));
    std::fs::write(
        directory.join("helper"),
        b"synthetic helper bytes; not executable",
    )
    .unwrap();
    let output = generate(
        directory,
        "schema-fixture",
        "manifest.json",
        "manifest.json",
        "examples",
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let examples = directory.join("examples");
    for backend in ["docker", "kubernetes"] {
        for mode in ["fresh", "in_place"] {
            for shape in ["task", "suite"] {
                let path = examples.join(format!("{backend}-{mode}-{shape}.json"));
                let bytes = std::fs::read(&path).unwrap();
                let config: EvalRunConfig = serde_json::from_slice(&bytes).unwrap();
                config.validate().unwrap();
                assert_eq!(config.schema, "aiperf.eval/2");
                assert_eq!(config.is_suite(), shape == "suite");
                assert_eq!(
                    config.resolve_budgets(None).unwrap().policy,
                    BudgetPolicy::ReadyV2
                );
                let sandbox = config.sandbox.unwrap();
                assert_eq!(
                    sandbox.backend,
                    if backend == "docker" {
                        SandboxBackend::Docker
                    } else {
                        SandboxBackend::Kubernetes
                    }
                );
                assert_eq!(
                    sandbox.verify,
                    if mode == "fresh" {
                        VerifyMode::Fresh
                    } else {
                        VerifyMode::InPlace
                    }
                );
                assert_eq!(sandbox.kubernetes.is_some(), backend == "kubernetes");
                assert_eq!(sandbox.image_ledger.is_some(), backend == "docker");
            }
        }
    }
    let prepared: Value =
        serde_json::from_slice(&std::fs::read(examples.join("prepared-images.json")).unwrap())
            .unwrap();
    assert_eq!(prepared["schema"], "aiperf.eval.prepared-registry-images/1");
    let entry = &prepared["entries"][0];
    assert_eq!(
        entry["source_digest"],
        serde_json::to_value(source).unwrap()
    );
    assert_eq!(
        entry["normalized_package_digest"],
        serde_json::to_value(package).unwrap()
    );
    let identity: RegistryImageIdentity = serde_json::from_value(entry["image"].clone()).unwrap();
    verify_registry_metadata(
        &identity,
        entry["manifest_json"].as_str().unwrap().as_bytes(),
        entry["config_json"].as_str().unwrap().as_bytes(),
    )
    .unwrap();
    assert_eq!(std::fs::read_dir(examples).unwrap().count(), 9);
    for descriptor in [Value::Null, json!([]), json!("invalid"), json!({})] {
        let mut malformed = manifest.clone();
        if descriptor.is_null() {
            malformed.as_object_mut().unwrap().remove("config");
        } else {
            malformed["config"] = descriptor;
        }
        write_json(&directory.join("malformed.json"), &malformed);
        for (task_manifest, helper_manifest) in [
            ("malformed.json", "manifest.json"),
            ("manifest.json", "malformed.json"),
        ] {
            let output = generate(
                directory,
                "schema-fixture",
                task_manifest,
                helper_manifest,
                "refused",
            );
            assert_eq!(output.status.code(), Some(2));
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(
                stderr.contains("matching platform manifest/config"),
                "{stderr}"
            );
            assert!(!stderr.contains("Traceback"), "{stderr}");
            assert!(!directory.join("refused").exists());
        }
    }
    let output = generate(
        directory,
        "unlocked",
        "manifest.json",
        "manifest.json",
        "refused",
    );
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("not in the lock"));
    assert!(!stderr.contains("Traceback"));
    assert!(!directory.join("refused").exists());
}
