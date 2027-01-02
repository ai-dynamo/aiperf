// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming data proof controls; not registry acquisition or provider execution.

use std::io::{self, Read};

use sha2::{Digest, Sha256};

use super::super::{
    ImagePlatform, MAX_REGISTRY_METADATA_BYTES, REGISTRY_IMAGE_SCHEMA, RegistryImageIdentity,
    verify_image_manifest_config, verify_registry_metadata,
};

fn digest(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

fn manifest(config: &[u8]) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": digest(config), "size": config.len()},
        "layers": [],
    })).unwrap()
}

struct Fragmented<'a>(&'a [u8]);
impl Read for Fragmented<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let count = output.len().min(997).min(self.0.len());
        output[..count].copy_from_slice(&self.0[..count]);
        self.0 = &self.0[count..];
        Ok(count)
    }
}

#[test]
fn large_local_config_streams_without_inheriting_the_registry_cap() {
    let config = serde_json::to_vec(&serde_json::json!({
        "os": "linux", "architecture": "amd64",
        "config": {"Labels": {"private": "x".repeat(MAX_REGISTRY_METADATA_BYTES + 1)}},
    }))
    .unwrap();
    let manifest = manifest(&config);
    let platform = verify_image_manifest_config(
        &digest(&manifest),
        &digest(&config),
        Fragmented(&manifest),
        Fragmented(&config),
    )
    .unwrap();
    assert_eq!(
        platform,
        ImagePlatform {
            os: "linux".into(),
            architecture: "amd64".into(),
            variant: None
        }
    );
    let registry = RegistryImageIdentity {
        schema: REGISTRY_IMAGE_SCHEMA.into(),
        repository: "registry.example/tasks/image".into(),
        manifest_digest: digest(&manifest),
        config_digest: digest(&config),
        platform,
    };
    assert!(verify_registry_metadata(&registry, &manifest, &config).is_err());
}

#[test]
fn streaming_projection_preserves_last_member_and_consumed_shape_semantics() {
    let config = br#"{"os":true,"os":"linux","architecture":"arm64","variant":null,"variant":"v8","ignored":{"private":"metadata-canary"}}"#;
    let manifest_text = format!(
        r#"{{"schemaVersion":1,"schemaVersion":2,"mediaType":false,"mediaType":"application/vnd.oci.image.manifest.v1+json","config":null,"config":{{"mediaType":"application/vnd.oci.image.config.v1+json","digest":"{}","size":{}}},"layers":{{}},"layers":[]}}"#,
        digest(config),
        config.len()
    );
    let platform = verify_image_manifest_config(
        &digest(manifest_text.as_bytes()),
        &digest(config),
        Fragmented(manifest_text.as_bytes()),
        Fragmented(config),
    )
    .unwrap();
    assert_eq!(
        platform,
        ImagePlatform {
            os: "linux".into(),
            architecture: "arm64".into(),
            variant: Some("v8".into())
        }
    );
    let null_variant = br#"{"os":"linux","architecture":"arm64","variant":null}"#;
    let null_manifest = manifest(null_variant);
    assert!(
        verify_image_manifest_config(
            &digest(&null_manifest),
            &digest(null_variant),
            null_manifest.as_slice(),
            null_variant.as_slice()
        )
        .is_err()
    );
}

#[test]
fn complete_stream_hash_size_and_trailing_json_are_required() {
    let config = b"{\"os\":\"linux\",\"architecture\":\"amd64\"} \n\t";
    let original = manifest(config);
    verify_image_manifest_config(
        &digest(&original),
        &digest(config),
        Fragmented(&original),
        Fragmented(config),
    )
    .unwrap();
    let mut trailing = config.to_vec();
    trailing.extend_from_slice(b"{}");
    let trailing_manifest = manifest(&trailing);
    assert!(
        verify_image_manifest_config(
            &digest(&trailing_manifest),
            &digest(&trailing),
            trailing_manifest.as_slice(),
            trailing.as_slice()
        )
        .is_err()
    );
    let mut wrong_size: serde_json::Value = serde_json::from_slice(&original).unwrap();
    wrong_size["config"]["size"] = (config.len() - 1).into();
    let wrong_size = serde_json::to_vec(&wrong_size).unwrap();
    assert!(
        verify_image_manifest_config(
            &digest(&wrong_size),
            &digest(config),
            wrong_size.as_slice(),
            config.as_slice()
        )
        .is_err()
    );
    let wrong = verify_image_manifest_config(
        &digest(&original),
        &format!("sha256:{}", "e".repeat(64)),
        original.as_slice(),
        config.as_slice(),
    )
    .unwrap_err();
    assert!(!wrong.to_string().contains("amd64"));
}

#[test]
fn index_presence_and_reader_failures_are_not_selected_configuration_proof() {
    let config = br#"{"os":"linux","architecture":"amd64"}"#;
    let mut raw: serde_json::Value = serde_json::from_slice(&manifest(config)).unwrap();
    raw["manifests"] = serde_json::Value::Null;
    let index = serde_json::to_vec(&raw).unwrap();
    assert!(
        verify_image_manifest_config(
            &digest(&index),
            &digest(config),
            index.as_slice(),
            config.as_slice()
        )
        .is_err()
    );
    struct Failed;
    impl Read for Failed {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("private reader diagnostic"))
        }
    }
    let raw = manifest(config);
    let error =
        verify_image_manifest_config(&digest(&raw), &digest(config), raw.as_slice(), Failed)
            .unwrap_err();
    assert!(!error.to_string().contains("private reader diagnostic"));
}
