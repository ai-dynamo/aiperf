// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded immutable OCI config preparation, with no registry effects.

use std::collections::BTreeMap;

use crate::model::wire::image::RegistryImageIdentity;
use crate::model::wire::image::verify_registry_metadata;
use serde::Deserialize;

use crate::kubernetes::KubernetesTaskError;

/// A platform manifest/config verified against the prepared registry identity.
/// No client, credential, task mutation or Docker-local identifier enters here.
#[derive(Clone)]
#[cfg_attr(
    all(not(feature = "kubernetes"), not(test)),
    expect(
        dead_code,
        reason = "only the Pod plan reads the verified user, directory and environment"
    )
)]
pub struct KubernetesPreparedImage {
    pub(crate) identity: RegistryImageIdentity,
    pub(crate) user: String,
    pub(crate) working_directory: String,
    pub(crate) environment: BTreeMap<String, String>,
}

impl KubernetesPreparedImage {
    /// Retains explicitly synthetic fixture parts without claiming metadata verification.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn from_fixture_parts_for_probe(
        identity: RegistryImageIdentity,
        user: String,
        working_directory: String,
        environment: BTreeMap<String, String>,
    ) -> Self {
        Self {
            identity,
            user,
            working_directory,
            environment,
        }
    }

    /// Verify raw metadata bytes, then resolve immutable OCI config defaults.
    /// Unknown OCI extension fields are permitted; selected fields remain typed.
    pub fn from_verified_metadata(
        identity: RegistryImageIdentity,
        manifest_bytes: &[u8],
        config_bytes: &[u8],
    ) -> Result<Self, KubernetesTaskError> {
        verify_registry_metadata(&identity, manifest_bytes, config_bytes).map_err(|_| {
            KubernetesTaskError::Admission("registry manifest/config verification failed".into())
        })?;
        let config: ImageConfig = serde_json::from_slice(config_bytes).map_err(|_| {
            KubernetesTaskError::Admission("registry image config is malformed".into())
        })?;
        let config = config.config.unwrap_or_default();
        let mut environment = BTreeMap::new();
        let entries = config.env.unwrap_or_default();
        if entries.len() > 4096 {
            return Err(KubernetesTaskError::Admission(
                "too many image environment entries".into(),
            ));
        }
        for entry in entries {
            let (key, value) = entry.split_once('=').ok_or_else(|| {
                KubernetesTaskError::Admission("invalid image environment entry".into())
            })?;
            if key.is_empty()
                || key.contains('\0')
                || value.contains('\0')
                || environment.insert(key.into(), value.into()).is_some()
            {
                return Err(KubernetesTaskError::Admission(
                    "invalid or duplicate image environment entry".into(),
                ));
            }
        }
        let user = config
            .user
            .filter(|user| !user.is_empty())
            .unwrap_or_else(|| "0:0".into());
        let working_directory = config
            .working_dir
            .filter(|cwd| !cwd.is_empty())
            .unwrap_or_else(|| "/".into());
        if user.len() > 4096
            || user.contains('\0')
            || !working_directory.starts_with('/')
            || working_directory.contains('\0')
        {
            return Err(KubernetesTaskError::Admission(
                "invalid image user or working directory".into(),
            ));
        }
        Ok(Self {
            identity,
            user,
            working_directory,
            environment,
        })
    }

    /// Verified immutable image identity, not a Docker-local image ID.
    pub fn identity(&self) -> &RegistryImageIdentity {
        &self.identity
    }
}

#[derive(Deserialize)]
struct ImageConfig {
    config: Option<ExecutionConfig>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::image::ImagePlatform;
    use crate::model::wire::image::REGISTRY_IMAGE_SCHEMA;
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

    fn metadata(config: Value) -> (RegistryImageIdentity, Vec<u8>, Vec<u8>) {
        let config = serde_json::to_vec(&config).unwrap();
        let config_digest = format!("sha256:{:x}", Sha256::digest(&config));
        let manifest = serde_json::to_vec(&json!({
            "schemaVersion":2, "mediaType":"application/vnd.oci.image.manifest.v1+json",
            "config":{"mediaType":"application/vnd.oci.image.config.v1+json", "digest":config_digest, "size":config.len()},
            "layers":[]
        })).unwrap();
        let identity = RegistryImageIdentity {
            schema: REGISTRY_IMAGE_SCHEMA.into(),
            repository: "registry.example/task".into(),
            manifest_digest: format!("sha256:{:x}", Sha256::digest(&manifest)),
            config_digest,
            platform: ImagePlatform {
                os: "linux".into(),
                architecture: "amd64".into(),
                variant: None,
            },
        };
        (identity, manifest, config)
    }

    #[test]
    fn verified_config_retains_named_user_environment_and_workdir() {
        let (identity, manifest, config) = metadata(
            json!({"os":"linux", "architecture":"amd64", "config": {
                "User":"developer:staff", "Env":["PATH=/image/bin", "EMPTY="], "WorkingDir":"/image/repo", "Entrypoint":["/init"]
            }}),
        );
        let prepared =
            KubernetesPreparedImage::from_verified_metadata(identity.clone(), &manifest, &config)
                .unwrap();
        assert_eq!(prepared.identity(), &identity);
        assert_eq!(prepared.user, "developer:staff");
        assert_eq!(prepared.working_directory, "/image/repo");
        assert_eq!(prepared.environment["PATH"], "/image/bin");
        assert_eq!(prepared.environment["EMPTY"], "");
        let mut corrupt = config.clone();
        corrupt.push(b' ');
        assert!(
            KubernetesPreparedImage::from_verified_metadata(identity, &manifest, &corrupt).is_err()
        );
    }

    #[test]
    fn metadata_refuses_wrong_platform_and_ambiguous_environment() {
        for config in [
            json!({"os":"linux", "architecture":"arm64", "config":{}}),
            json!({"os":"linux", "architecture":"amd64", "config":{"Env":["A=x", "A=y"]}}),
            json!({"os":"linux", "architecture":"amd64", "config":{"Env":["missing-equals"]}}),
            json!({"os":"linux", "architecture":"amd64", "config":{"WorkingDir":"relative"}}),
        ] {
            let (identity, manifest, config) = metadata(config);
            assert!(
                KubernetesPreparedImage::from_verified_metadata(identity, &manifest, &config)
                    .is_err()
            );
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ExecutionConfig {
    user: Option<String>,
    env: Option<Vec<String>>,
    working_dir: Option<String>,
}
