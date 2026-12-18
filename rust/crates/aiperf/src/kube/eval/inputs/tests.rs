// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure input-staging producer controls: no registry, credentials or provider effects.

use super::*;
use aiperf_eval::execution::task::image::registry::{
    PREPARED_REGISTRY_PROGRAM_IMAGES_SCHEMA, PreparedRegistryImageEntry,
    PreparedRegistryVerifierEntry,
};
use aiperf_eval::model::wire::image::ImagePlatform;
use aiperf_eval::model::wire::image::REGISTRY_IMAGE_SCHEMA;
use aiperf_eval::model::wire::image::RegistryImageIdentity;
use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

fn program() -> BoundHarborTask {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("tests")).unwrap();
    std::fs::write(root.path().join("instruction.md"), "Root").unwrap();
    std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
    let mut config = "schema_version = '1.0'\nmulti_step_reward_strategy = 'mean'\n[environment]\ndocker_image = 'agent:source'\nworkdir = '/work'\n".to_owned();
    for ordinal in 0..2 {
        let path = root.path().join(format!("steps/step-{ordinal}"));
        std::fs::create_dir_all(path.join("tests")).unwrap();
        std::fs::write(path.join("instruction.md"), format!("Step {ordinal}")).unwrap();
        std::fs::write(
            path.join("tests/source-marker"),
            format!("private-source-{ordinal}"),
        )
        .unwrap();
        config.push_str(&format!("[[steps]]\nname = 'step-{ordinal}'\n[steps.verifier]\nenvironment_mode = 'separate'\n[steps.verifier.environment]\ndocker_image = 'checker:{ordinal}'\nworkdir = '/checker-{ordinal}'\n"));
    }
    std::fs::write(root.path().join("task.toml"), config).unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
        .unwrap();
    let identity = aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_package(
        &imported, "program",
    );
    aiperf_eval::execution::task::harbor::OriginalHarborTask::materialize(imported)
        .unwrap()
        .bind_step(identity, 0, None)
        .unwrap()
}

fn image(repository: &str) -> (RegistryImageIdentity, String, String) {
    let config = r#"{"os":"linux","architecture":"amd64","config":{}}"#.to_owned();
    let config_digest = format!("sha256:{:x}", Sha256::digest(config.as_bytes()));
    let manifest = serde_json::to_string(&serde_json::json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": config_digest, "size": config.len()}, "layers": []
    })).unwrap();
    (
        RegistryImageIdentity {
            schema: REGISTRY_IMAGE_SCHEMA.into(),
            repository: repository.into(),
            manifest_digest: format!("sha256:{:x}", Sha256::digest(manifest.as_bytes())),
            config_digest,
            platform: ImagePlatform {
                os: "linux".into(),
                architecture: "amd64".into(),
                variant: None,
            },
        },
        manifest,
        config,
    )
}

fn manifest(first: &BoundHarborTask) -> PreparedRegistryImages {
    let tasks = first.clone().into_program_bindings().unwrap();
    let (agent, agent_manifest, agent_config) = image("registry.example/tasks/agent");
    PreparedRegistryImages {
        schema: PREPARED_REGISTRY_PROGRAM_IMAGES_SCHEMA.into(),
        entries: tasks
            .iter()
            .map(|task| {
                let ordinal = task.original_step().ordinal();
                let binding = task.verifier.as_ref().unwrap();
                let (verifier, manifest_json, config_json) =
                    image(&format!("registry.example/tasks/verifier-{ordinal}"));
                PreparedRegistryImageEntry {
                    task: task.manifest.name.clone(),
                    source_digest: task.manifest.source_digest.clone(),
                    normalized_package_digest: task.manifest.normalized_package_digest.clone(),
                    image: agent.clone(),
                    manifest_json: agent_manifest.clone(),
                    config_json: agent_config.clone(),
                    authored_step_ordinal: Some(ordinal),
                    verifier: Some(PreparedRegistryVerifierEntry {
                        source_digest: binding.source_digest.clone(),
                        workdir: binding.workdir.clone().unwrap(),
                        uv_is_proven: true,
                        image: verifier,
                        manifest_json,
                        config_json,
                    }),
                }
            })
            .collect(),
    }
}

#[test]
fn input_staging_expands_original_first_binding_and_validates_every_verifier() {
    let first = program();
    let metadata = manifest(&first);
    assert_ne!(
        metadata.entries[0].verifier.as_ref().unwrap().source_digest,
        metadata.entries[1].verifier.as_ref().unwrap().source_digest
    );
    validate_selected_image_bindings(std::slice::from_ref(&first), &metadata).unwrap();
    let mut missing = metadata.clone();
    missing.entries.pop();
    assert!(validate_selected_image_bindings(std::slice::from_ref(&first), &missing).is_err());
    let mut source = metadata.clone();
    source.entries[1].verifier.as_mut().unwrap().source_digest =
        aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"foreign");
    assert!(validate_selected_image_bindings(std::slice::from_ref(&first), &source).is_err());
    let mut reordered = metadata;
    reordered.entries.swap(0, 1);
    assert!(validate_selected_image_bindings(&[first], &reordered).is_err());
}

/// `--token-origin` only carries meaning through `--registry-credentials`; without it the
/// flag would be silently ignored, so the CLI must reject the orphaned combination.
#[test]
fn token_origin_without_registry_credentials_is_a_usage_error() {
    let command = super::super::completion_command();
    let base = [
        "aiperf kube eval",
        "inputs",
        "publish",
        "--config",
        "config.toml",
        "--lock",
        "lock.json",
        "--prepared-images",
        "images.json",
        "--repository",
        "registry.example.com/eval",
    ];
    let error = command
        .clone()
        .try_get_matches_from(
            base.iter()
                .copied()
                .chain(["--token-origin", "https://auth.example.com"]),
        )
        .expect_err("--token-origin without --registry-credentials must be rejected");
    assert_eq!(
        error.kind(),
        clap::error::ErrorKind::MissingRequiredArgument
    );
    let rendered = error.to_string();
    assert!(rendered.contains("--token-origin"), "{rendered}");
    assert!(rendered.contains("--registry-credentials"), "{rendered}");
    command
        .try_get_matches_from(base.iter().copied().chain([
            "--registry-credentials",
            "credentials.json",
            "--token-origin",
            "https://auth.example.com",
        ]))
        .expect("--token-origin with --registry-credentials must parse");
}
