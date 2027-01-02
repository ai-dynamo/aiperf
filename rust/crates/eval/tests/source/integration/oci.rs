// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact OCI envelope/config binding precedes archive acquisition.

use aiperf_eval::model::wire::input::EvalInput;
use aiperf_eval::source::inputs::{
    ArchiveReceipt, InputFormat,
    oci::{InputArtifactManifest, InputArtifactMetadata, MAX_CONFIG_BYTES},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn receipt() -> ArchiveReceipt {
    ArchiveReceipt {
        compressed_sha256: "a".repeat(64),
        compressed_bytes: 100,
        expanded_bytes: 2048,
        entries: 4,
        input_manifest_sha256: "b".repeat(64),
    }
}
fn digest(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}
fn reference(metadata: &InputArtifactMetadata) -> EvalInput {
    EvalInput {
        repository: "registry.example/fixture/input".into(),
        manifest_digest: metadata.manifest_digest(),
        input_manifest_sha256: receipt().input_manifest_sha256,
        max_compressed_bytes: 100,
        max_expanded_bytes: 2048,
        max_entries: 4,
    }
}

#[test]
fn metadata_is_deterministic_platform_independent_and_descriptor_bound() {
    let metadata = InputArtifactMetadata::from_archive(InputFormat::V1, &receipt()).unwrap();
    let repeated = InputArtifactMetadata::from_archive(InputFormat::V1, &receipt()).unwrap();
    assert_eq!(metadata.manifest_bytes(), repeated.manifest_bytes());
    assert_eq!(metadata.config_bytes(), repeated.config_bytes());
    let manifest =
        InputArtifactManifest::verify(&reference(&metadata), metadata.manifest_bytes()).unwrap();
    assert_eq!(manifest.config().digest(), digest(metadata.config_bytes()));
    assert_eq!(manifest.payload().size(), 100);
    let verified = manifest.verify_config(metadata.config_bytes()).unwrap();
    assert_eq!(
        verified.payload().digest(),
        format!("sha256:{}", receipt().compressed_sha256)
    );
    assert!(verified.acquire(&b"not a valid archive"[..]).is_err());
}

#[test]
fn a_rebound_manifest_cannot_substitute_images_indexes_external_urls_or_extra_layers() {
    let metadata = InputArtifactMetadata::from_archive(InputFormat::V1, &receipt()).unwrap();
    for case in 0..9 {
        let mut manifest: Value = serde_json::from_slice(metadata.manifest_bytes()).unwrap();
        match case {
            0 => manifest["schemaVersion"] = json!(1),
            1 => manifest["artifactType"] = json!("application/vnd.oci.image.config.v1+json"),
            2 => {
                manifest["layers"][0]["mediaType"] =
                    json!("application/vnd.oci.image.layer.v1.tar+gzip")
            }
            3 => {
                let extra = manifest["layers"][0].clone();
                manifest["layers"].as_array_mut().unwrap().push(extra);
            }
            4 => {
                manifest["layers"][0]["urls"] =
                    json!(["https://private-origin-canary.invalid/payload"])
            }
            5 => manifest["config"]["size"] = json!(MAX_CONFIG_BYTES + 1),
            6 => manifest["config"]["digest"] = json!("sha256:malformed"),
            7 => manifest["manifests"] = json!([]),
            _ => {
                manifest["config"]["mediaType"] = json!("application/vnd.oci.image.config.v1+json")
            }
        }
        let bytes = serde_json::to_vec(&manifest).unwrap();
        let reference = EvalInput {
            manifest_digest: digest(&bytes),
            ..reference(&metadata)
        };
        let error = InputArtifactManifest::verify(&reference, &bytes)
            .err()
            .unwrap()
            .to_string();
        assert!(!error.contains("private-origin-canary"));
    }
    let wrong = EvalInput {
        manifest_digest: format!("sha256:{}", "0".repeat(64)),
        ..reference(&metadata)
    };
    assert!(InputArtifactManifest::verify(&wrong, metadata.manifest_bytes()).is_err());
}

#[test]
fn each_input_format_requires_its_exact_artifact_config_and_layer_media_triple() {
    for (format, other) in [
        (InputFormat::V1, InputFormat::V2),
        (InputFormat::V2, InputFormat::V1),
    ] {
        let metadata = InputArtifactMetadata::from_archive(format, &receipt()).unwrap();
        let other = InputArtifactMetadata::from_archive(other, &receipt()).unwrap();
        let opposite: Value = serde_json::from_slice(other.manifest_bytes()).unwrap();
        let original: Value = serde_json::from_slice(metadata.manifest_bytes()).unwrap();
        InputArtifactManifest::verify(&reference(&metadata), metadata.manifest_bytes()).unwrap();
        for part in ["artifact", "config", "layer"] {
            let mut manifest = original.clone();
            match part {
                "artifact" => manifest["artifactType"] = opposite["artifactType"].clone(),
                "config" => {
                    manifest["config"]["mediaType"] = opposite["config"]["mediaType"].clone()
                }
                "layer" => {
                    manifest["layers"][0]["mediaType"] = opposite["layers"][0]["mediaType"].clone()
                }
                _ => unreachable!(),
            }
            let bytes = serde_json::to_vec(&manifest).unwrap();
            let reference = EvalInput {
                manifest_digest: digest(&bytes),
                ..reference(&metadata)
            };
            assert!(
                InputArtifactManifest::verify(&reference, &bytes).is_err(),
                "{format:?}/{part}"
            );
        }
    }
}

#[test]
fn descriptor_bound_config_cannot_change_receipts_or_extraction_bounds() {
    let metadata = InputArtifactMetadata::from_archive(InputFormat::V1, &receipt()).unwrap();
    for case in 0..6 {
        let mut config: Value = serde_json::from_slice(metadata.config_bytes()).unwrap();
        match case {
            0 => config["compressedSha256"] = json!("c".repeat(64)),
            1 => config["compressedBytes"] = json!(99),
            2 => config["inputManifestSha256"] = json!("c".repeat(64)),
            3 => config["expandedBytes"] = json!(2049),
            4 => config["entries"] = json!(5),
            _ => config["unknown"] = json!("private-receipt-canary"),
        }
        let config = serde_json::to_vec(&config).unwrap();
        let mut manifest: Value = serde_json::from_slice(metadata.manifest_bytes()).unwrap();
        manifest["config"]["digest"] = json!(digest(&config));
        manifest["config"]["size"] = json!(config.len());
        let manifest = serde_json::to_vec(&manifest).unwrap();
        let reference = EvalInput {
            manifest_digest: digest(&manifest),
            ..reference(&metadata)
        };
        let manifest = InputArtifactManifest::verify(&reference, &manifest).unwrap();
        let error = manifest.verify_config(&config).err().unwrap().to_string();
        assert!(!error.contains("private-receipt-canary"));
    }
    let manifest =
        InputArtifactManifest::verify(&reference(&metadata), metadata.manifest_bytes()).unwrap();
    assert!(manifest.verify_config(b"{}").is_err());
}
