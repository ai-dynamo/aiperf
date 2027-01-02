// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable registry image values, distinct from Docker-local image IDs.

mod metadata;

use serde::{Deserialize, Serialize};
#[cfg(test)]
use sha2::{Digest, Sha256};

/// The provenance of an immutable environment image input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageSourceKind {
    /// A standard task's selected environment or private verifier build context.
    TaskDockerfile,
    /// A task-authored image selector, resolved and pinned by the image provider.
    Prebuilt,
    /// A single-file JSON task package's immutable environment artifact.
    LegacyArtifact,
}

/// Maximum bytes for one prepared registry manifest or config.
pub const MAX_REGISTRY_METADATA_BYTES: usize = 4 * 1024 * 1024;

/// Version of the platform-specific registry image identity.
pub const REGISTRY_IMAGE_SCHEMA: &str = "aiperf.eval.registry-image/1";

/// Exact OCI platform; no host-platform inference or architecture normalization.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ImagePlatform {
    /// OCI operating system, for example `linux`.
    pub os: String,
    /// OCI architecture, for example `amd64` or `arm64`.
    pub architecture: String,
    /// Optional OCI variant, for example `v8`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
}

impl ImagePlatform {
    /// Validates canonical bounded OCI platform tokens.
    pub fn validate(&self) -> Result<(), ImageIdentityError> {
        let token = |value: &str| {
            !value.is_empty()
                && value.len() <= 32
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
        };
        if !token(&self.os)
            || !token(&self.architecture)
            || self.variant.as_deref().is_some_and(|value| !token(value))
            || matches!(self.architecture.as_str(), "x86_64" | "aarch64")
        {
            return Err(ImageIdentityError::Platform);
        }
        Ok(())
    }
}

/// One platform-specific OCI/Docker registry manifest and its image config.
/// A multi-platform index digest is not a substitute for the platform manifest.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RegistryImageIdentity {
    /// Must be [`REGISTRY_IMAGE_SCHEMA`].
    pub schema: String,
    /// Explicit registry host and repository path, without tag or credentials.
    pub repository: String,
    /// Platform manifest digest (`sha256:<64 lowercase hex>`), not a local image ID.
    pub manifest_digest: String,
    /// Image config digest (`sha256:<64 lowercase hex>`).
    pub config_digest: String,
    /// Exact platform established by the prepared manifest/config.
    pub platform: ImagePlatform,
}

impl RegistryImageIdentity {
    /// Validates the value shape; registry bytes must be verified separately.
    pub fn validate(&self) -> Result<(), ImageIdentityError> {
        if self.schema != REGISTRY_IMAGE_SCHEMA {
            return Err(ImageIdentityError::Schema);
        }
        validate_repository(&self.repository)?;
        if !is_sha256_digest(&self.manifest_digest) || !is_sha256_digest(&self.config_digest) {
            return Err(ImageIdentityError::Digest);
        }
        self.platform.validate()
    }

    /// Immutable pull selector. Call [`Self::validate`] before admitting it.
    pub fn image_reference(&self) -> String {
        format!("{}@{}", self.repository, self.manifest_digest)
    }
}

/// The helper init image and the static executable copied from it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HelperImageIdentity {
    /// Registry-backed, platform-specific immutable init image.
    pub image: RegistryImageIdentity,
    /// SHA-256 of the static helper executable (64 lowercase hex, no prefix).
    pub binary_sha256: String,
}

impl HelperImageIdentity {
    /// Validates immutable helper image and binary identity.
    pub fn validate(&self) -> Result<(), ImageIdentityError> {
        self.image.validate()?;
        if !is_sha256_hex(&self.binary_sha256) {
            return Err(ImageIdentityError::Digest);
        }
        Ok(())
    }
}

/// Invalid portable image authoring. Diagnostics never echo untrusted selectors.
#[derive(Debug)]
pub enum ImageIdentityError {
    /// Unknown image identity version.
    Schema,
    /// A tag, local ID, URL, credential or ambiguous repository was supplied.
    Repository,
    /// A digest has an unsupported algorithm, case or length.
    Digest,
    /// The platform is absent, noncanonical or malformed.
    Platform,
    /// Registry bytes contradict the pinned metadata or are not a platform manifest.
    Metadata,
}

impl std::fmt::Display for ImageIdentityError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Schema => "registry image schema must be aiperf.eval.registry-image/1",
            Self::Repository => "image repository must explicitly name a registry and repository without tag, digest or credentials; Docker-local IDs are not registry manifests",
            Self::Digest => "image and binary digests must be canonical lowercase SHA-256",
            Self::Platform => "image platform requires canonical bounded OCI os/architecture/variant tokens",
            Self::Metadata => "registry image metadata does not match its platform manifest/config identity",
        })
    }
}

impl std::error::Error for ImageIdentityError {}

/// Whether namespace-local kubelet pull-secret names are unique DNS subdomains.
/// Only references cross the task boundary; credential bytes never do.
pub fn image_pull_secrets_are_valid(names: &[String]) -> bool {
    let mut seen = std::collections::BTreeSet::new();
    names.iter().all(|name| {
        !name.is_empty()
            && name.len() <= 253
            && name.split('.').all(|label| {
                !label.is_empty()
                    && label.as_bytes()[0].is_ascii_alphanumeric()
                    && label.as_bytes()[label.len() - 1].is_ascii_alphanumeric()
                    && label.bytes().all(|byte| {
                        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'
                    })
            })
            && seen.insert(name)
    })
}

/// Whether a value is a canonical SHA-256 digest, including its algorithm prefix.
pub fn is_sha256_digest(value: &str) -> bool {
    value.strip_prefix("sha256:").is_some_and(is_sha256_hex)
}

/// Whether a value is exactly 64 lowercase SHA-256 hexadecimal digits.
pub fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Validates an explicit registry host/repository without tags, digests or credentials.
/// Shared by task images and immutable detached input artifacts.
pub fn validate_repository(value: &str) -> Result<(), ImageIdentityError> {
    let fail = || ImageIdentityError::Repository;
    if value.len() > 255 {
        return Err(fail());
    }
    let (registry, repository) = value.split_once('/').ok_or_else(fail)?;
    let (host, port) = registry
        .split_once(':')
        .map_or((registry, None), |(host, port)| (host, Some(port)));
    if !(host == "localhost" || host.contains('.') || port.is_some())
        || host.split('.').any(|part| {
            part.is_empty()
                || part.starts_with('-')
                || part.ends_with('-')
                || !part
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        })
        || port.is_some_and(|port| {
            port.is_empty()
                || !port.bytes().all(|byte| byte.is_ascii_digit())
                || port.parse::<u16>().ok().is_none_or(|port| port == 0)
        })
        || repository.split('/').any(|part| {
            part.is_empty()
                || !part.as_bytes()[0].is_ascii_alphanumeric()
                || !part.as_bytes()[part.len() - 1].is_ascii_alphanumeric()
                || !part.bytes().all(|byte| {
                    byte.is_ascii_lowercase()
                        || byte.is_ascii_digit()
                        || matches!(byte, b'.' | b'_' | b'-')
                })
                || part.contains("..")
        })
    {
        return Err(fail());
    }
    Ok(())
}

/// Prove fetched registry bytes match the authored platform-specific manifest,
/// config digest and platform. Multi-platform indexes, local Docker inspection
/// output and a bare digest are never accepted as platform manifest metadata.
/// Bytes come from explicit preparation; this performs no fetching or publication.
pub fn verify_registry_metadata(
    identity: &RegistryImageIdentity,
    manifest_bytes: &[u8],
    config_bytes: &[u8],
) -> Result<(), ImageIdentityError> {
    identity.validate()?;
    if manifest_bytes.len() > MAX_REGISTRY_METADATA_BYTES
        || config_bytes.len() > MAX_REGISTRY_METADATA_BYTES
    {
        return Err(ImageIdentityError::Metadata);
    }
    let platform = verify_image_manifest_config(
        &identity.manifest_digest,
        &identity.config_digest,
        manifest_bytes,
        config_bytes,
    )?;
    if platform != identity.platform {
        return Err(ImageIdentityError::Metadata);
    }
    Ok(())
}

/// Verify actual single-platform manifest/config bytes independently of repository
/// naming, publication, Docker-local selectors or daemon addressability. Returns
/// the exact config platform without token validation or normalization; callers
/// must validate or compare it before selection and execution admission.
/// A Docker-local export can use this proof without inventing a registry identity.
/// Streams complete bytes without a local-image size cap or retaining unrelated
/// configuration fields. Callers retain actual I/O/cancellation custody of readers.
pub(crate) fn verify_image_manifest_config(
    manifest_digest: &str,
    config_digest: &str,
    manifest_reader: impl std::io::Read,
    config_reader: impl std::io::Read,
) -> Result<ImagePlatform, ImageIdentityError> {
    let (manifest, _, actual_manifest) = metadata::read(manifest_reader, metadata::Kind::Manifest)?;
    let (config, config_length, actual_config) =
        metadata::read(config_reader, metadata::Kind::Config)?;
    if actual_manifest != manifest_digest || actual_config != config_digest {
        return Err(ImageIdentityError::Metadata);
    }
    let media_type = manifest
        .get("mediaType")
        .and_then(serde_json::Value::as_str);
    let config_descriptor = manifest.get("config").ok_or(ImageIdentityError::Metadata)?;
    if manifest
        .get("schemaVersion")
        .and_then(serde_json::Value::as_u64)
        != Some(2)
        || !matches!(
            media_type,
            Some(
                "application/vnd.oci.image.manifest.v1+json"
                    | "application/vnd.docker.distribution.manifest.v2+json"
            )
        )
        || manifest.get("manifests").is_some()
        || !manifest
            .get("layers")
            .is_some_and(serde_json::Value::is_array)
        || config_descriptor
            .get("digest")
            .and_then(serde_json::Value::as_str)
            != Some(config_digest)
        || config_descriptor
            .get("size")
            .and_then(serde_json::Value::as_u64)
            != Some(config_length)
        || !matches!(
            config_descriptor
                .get("mediaType")
                .and_then(serde_json::Value::as_str),
            Some(
                "application/vnd.oci.image.config.v1+json"
                    | "application/vnd.docker.container.image.v1+json"
            )
        )
    {
        return Err(ImageIdentityError::Metadata);
    }
    let os = config
        .get("os")
        .and_then(serde_json::Value::as_str)
        .ok_or(ImageIdentityError::Metadata)?;
    let architecture = config
        .get("architecture")
        .and_then(serde_json::Value::as_str)
        .ok_or(ImageIdentityError::Metadata)?;
    let variant = match config.get("variant") {
        None => None,
        Some(serde_json::Value::String(value)) => Some(value.clone()),
        Some(_) => return Err(ImageIdentityError::Metadata),
    };
    Ok(ImagePlatform {
        os: os.to_owned(),
        architecture: architecture.to_owned(),
        variant,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> RegistryImageIdentity {
        RegistryImageIdentity {
            schema: REGISTRY_IMAGE_SCHEMA.to_owned(),
            repository: "registry.example/tasks/task".to_owned(),
            manifest_digest: format!("sha256:{}", "a".repeat(64)),
            config_digest: format!("sha256:{}", "b".repeat(64)),
            platform: ImagePlatform {
                os: "linux".to_owned(),
                architecture: "amd64".to_owned(),
                variant: None,
            },
        }
    }

    #[test]
    fn registry_manifest_is_not_a_docker_local_id() {
        let mut value = image();
        value.validate().unwrap();
        assert_eq!(
            value.image_reference(),
            format!("registry.example/tasks/task@sha256:{}", "a".repeat(64))
        );
        for bad in [
            format!("sha256:{}", "a".repeat(64)),
            "ubuntu:latest".to_owned(),
            "registry.example/task:tag".to_owned(),
            "https://registry.example/task".to_owned(),
            "user:password@registry.example/task".to_owned(),
            "registry.example/task@sha256:dead".to_owned(),
            "registry.example/a/../task".to_owned(),
            "registry.example:0/task".to_owned(),
            "registry.example/task/".to_owned(),
        ] {
            value.repository = bad;
            assert!(value.validate().is_err(), "ambiguous repository admitted");
        }
    }

    #[test]
    fn local_export_manifest_config_proof_has_no_registry_or_addressability_assumption() {
        let config = serde_json::to_vec(&serde_json::json!({
            "os": "linux", "architecture": "arm64", "variant": "v8",
            "config": {"WorkingDir": "/checker", "Env": ["PRIVATE=metadata-canary"]},
            "rootfs": {"type": "layers", "diff_ids": []},
        }))
        .unwrap();
        let config_digest = format!("sha256:{:x}", Sha256::digest(&config));
        let manifest = serde_json::to_vec(&serde_json::json!({
            "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": config_digest, "size": config.len()},
            "layers": [],
        })).unwrap();
        let manifest_digest = format!("sha256:{:x}", Sha256::digest(&manifest));
        let platform = verify_image_manifest_config(
            &manifest_digest,
            &config_digest,
            manifest.as_slice(),
            config.as_slice(),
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
        let mut published = image();
        published.manifest_digest = manifest_digest.clone();
        published.config_digest = config_digest.clone();
        assert!(
            verify_registry_metadata(&published, manifest.as_slice(), config.as_slice()).is_err(),
            "registry still proves its declared platform, not just matching bytes"
        );
        published.platform = platform;
        verify_registry_metadata(&published, manifest.as_slice(), config.as_slice()).unwrap();
        let bad = verify_image_manifest_config(
            &manifest_digest,
            &format!("sha256:{}", "e".repeat(64)),
            manifest.as_slice(),
            config.as_slice(),
        )
        .unwrap_err();
        assert!(!bad.to_string().contains("metadata-canary"));
        assert!(
            verify_image_manifest_config(
                &config_digest,
                &manifest_digest,
                manifest.as_slice(),
                config.as_slice()
            )
            .is_err(),
            "manifest and config digest domains cannot be swapped"
        );
        let index = serde_json::to_vec(&serde_json::json!({"schemaVersion":2,"mediaType":"application/vnd.oci.image.index.v1+json","manifests":[]})).unwrap();
        let index_digest = format!("sha256:{:x}", Sha256::digest(&index));
        assert!(
            verify_image_manifest_config(
                &index_digest,
                &config_digest,
                index.as_slice(),
                config.as_slice()
            )
            .is_err(),
            "an index is not a selected platform manifest/config proof"
        );
    }

    #[test]
    fn registry_fields_platform_and_helper_digest_are_strict() {
        let value = image();
        let mut raw = serde_json::to_value(&value).unwrap();
        raw["image_id"] = "sha256:local".into();
        assert!(serde_json::from_value::<RegistryImageIdentity>(raw).is_err());
        for digest in [
            "sha256:abc".to_owned(),
            format!("sha256:{}", "A".repeat(64)),
            "b".repeat(64),
        ] {
            let mut bad = value.clone();
            bad.manifest_digest = digest;
            assert!(bad.validate().is_err());
        }
        let mut bad = value.clone();
        bad.schema = "aiperf.eval.image/2".to_owned();
        assert!(bad.validate().is_err());
        bad = value.clone();
        bad.platform.architecture = "x86_64".to_owned();
        assert!(bad.validate().is_err());
        let helper = HelperImageIdentity {
            image: value,
            binary_sha256: "c".repeat(64),
        };
        helper.validate().unwrap();
        let mut bad = helper;
        bad.binary_sha256 = format!("sha256:{}", "c".repeat(64));
        assert!(bad.validate().is_err());
    }
}
