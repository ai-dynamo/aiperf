// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Explicit foreground task-provider selection and prepared registry input.

use std::path::Path;
use std::sync::Arc;

use aiperf_eval::capture::run_config::{EvalRunConfig, SandboxBackend};
use aiperf_eval::execution::task::image::registry::PreparedRegistryImages;
use aiperf_eval::execution::task_runtime::TaskMechanismSource;
use anyhow::Context as _;

pub(super) fn is_kubernetes(config: &EvalRunConfig) -> bool {
    config
        .sandbox
        .as_ref()
        .is_some_and(|sandbox| sandbox.backend == SandboxBackend::Kubernetes)
}

/// The host Docker CLI task mechanism source.
///
/// Construction captures this process's CLI connection selection; it contacts
/// no daemon, so selection never depends on run configuration.
pub(super) fn docker_source() -> anyhow::Result<Arc<dyn TaskMechanismSource>> {
    Ok(Arc::new(
        aiperf_eval::docker::task_mechanism::DockerTaskMechanismSource::new(),
    ))
}

pub(super) fn prepared_images(
    config: &EvalRunConfig,
    base: &Path,
) -> anyhow::Result<Option<PreparedRegistryImages>> {
    let Some(kubernetes) = config
        .sandbox
        .as_ref()
        .and_then(|sandbox| sandbox.kubernetes.as_ref())
    else {
        return Ok(None);
    };
    let path = base.join(&kubernetes.prepared_images);
    let bytes = aiperf_eval::source::read_bounded_lock(&path, u64::MAX)?;
    PreparedRegistryImages::from_slice(&bytes)
        .map(Some)
        .with_context(|| format!("reading prepared registry images {}", path.display()))
}

#[cfg(feature = "eval-kubernetes")]
fn prepared_dind(
    placement: &aiperf_eval::capture::run_config::KubernetesSandboxConfig,
    manifest: &PreparedRegistryImages,
) -> anyhow::Result<Option<aiperf_eval::kubernetes::KubernetesPreparedImage>> {
    let Some(identity) = &placement.dind_image else {
        return Ok(None);
    };
    let (_, manifest_json, config_json) = manifest
        .image_metadata()
        .find(|(image, _, _)| *image == identity)
        .context("sandbox.kubernetes.dind_image requires exact prepared registry metadata")?;
    aiperf_eval::kubernetes::KubernetesPreparedImage::from_verified_metadata(
        identity.clone(),
        manifest_json.as_bytes(),
        config_json.as_bytes(),
    )
    .map(Some)
    .context("verifying configured DinD image metadata")
}

#[cfg(not(feature = "eval-kubernetes"))]
pub(super) const KUBERNETES_FEATURE_DISABLED: &str =
    "sandbox.backend: kubernetes requires a binary built with --features eval-kubernetes";

pub(super) fn source(config: &EvalRunConfig) -> anyhow::Result<Arc<dyn TaskMechanismSource>> {
    if !is_kubernetes(config) {
        anyhow::bail!("Kubernetes task source requires explicit sandbox.backend: kubernetes");
    }
    #[cfg(feature = "fake-container-runtime")]
    if std::env::var_os("AIPERF_EVAL_FAKE_CONTAINER_RUNTIME").is_some() {
        anyhow::bail!("fake container runtime cannot override explicit Kubernetes selection");
    }
    #[cfg(not(feature = "eval-kubernetes"))]
    anyhow::bail!(KUBERNETES_FEATURE_DISABLED);
    #[cfg(feature = "eval-kubernetes")]
    {
        let placement = config
            .sandbox
            .as_ref()
            .and_then(|sandbox| sandbox.kubernetes.as_ref())
            .context("Kubernetes selection requires sandbox.kubernetes")?;
        anyhow::ensure!(
            placement.prepared_images.is_absolute(),
            "sandbox.kubernetes.prepared_images must be resolved against the run configuration before provider selection"
        );
        let manifest = prepared_images(config, Path::new("/"))?
            .context("Kubernetes selection requires prepared registry images")?;
        let dind = prepared_dind(placement, &manifest)?;
        let mut seen = std::collections::BTreeSet::new();
        let mut images = Vec::new();
        for (identity, manifest_json, config_json) in manifest.image_metadata() {
            let image = aiperf_eval::kubernetes::KubernetesPreparedImage::from_verified_metadata(
                identity.clone(),
                manifest_json.as_bytes(),
                config_json.as_bytes(),
            )?;
            if seen.insert(identity.image_reference()) {
                images.push(image);
            }
        }
        use aiperf_kube::client::config::{KubeconfigPolicy, ResolveError};
        // Only configuration is resolved here, under the explicit policy (the
        // standard kubeconfig and the placement's exact context). Client
        // creation belongs to the worker runtime so its connection driver
        // survives for the task lifetime.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let resolved = runtime.block_on(aiperf_kube::client::config::resolve(
            None,
            Some(&placement.context),
            KubeconfigPolicy::Explicit,
        ));
        let resolved = match resolved {
            Err(ResolveError::Read(error)) => {
                return Err(anyhow::Error::new(error).context("reading explicit eval kubeconfig"));
            }
            resolved => {
                // The resolver refuses an absent context by name before
                // loading it; the placement validates itself first and owns
                // that refusal's wording.
                let is_context_present = !matches!(resolved, Err(ResolveError::ContextAbsent(_)));
                placement.validate_context_names(
                    is_context_present.then_some(placement.context.as_str()),
                )?;
                resolved.context("resolving explicit eval Kubernetes context")?
            }
        };
        Ok(Arc::new(
            aiperf_eval::kubernetes::KubernetesTaskMechanismSource::from_client_factory(
                resolved.config.cluster_url.to_string(),
                move || {
                    aiperf_kube::client::create_scoped_kubernetes_client_with_diagnostics(
                        resolved.clone(),
                    )
                    .map_err(|_| {
                        aiperf_eval::model::wire::task::runtime::TaskRuntimeError::Admission
                    })
                },
                placement.context.clone(),
                placement.namespace.clone(),
                placement.helper.clone(),
                images,
                dind,
            )?
            .with_image_pull_secrets(placement.image_pull_secrets.clone())?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> EvalRunConfig {
        serde_yaml::from_str(
            r#"
schema: aiperf.eval/1
dataset:
  kind: instruction
  instruction: test
endpoint_profiles:
  model:
    urls: [http://127.0.0.1:8000/v1]
    model: test
    streaming: true
agent:
  kind: native
  preset: echo
  limits:
    model_calls: 1
"#,
        )
        .unwrap()
    }

    fn placed(path: &Path) -> EvalRunConfig {
        let mut value = serde_json::to_value(config()).unwrap();
        value["schema"] = "aiperf.eval/2".into();
        value["sandbox"] = serde_json::json!({
            "backend": "kubernetes",
            "kubernetes": {
                "context": "explicit-context", "namespace": "eval-proof", "prepared_images": path,
                "helper": {"image": {
                    "schema": "aiperf.eval.registry-image/1", "repository": "registry.example/eval/helper",
                    "manifest_digest": format!("sha256:{}", "a".repeat(64)),
                    "config_digest": format!("sha256:{}", "b".repeat(64)),
                    "platform": {"os": "linux", "architecture": "amd64"}
                }, "binary_sha256": "c".repeat(64)}
            }
        });
        serde_json::from_value(value).unwrap()
    }

    #[cfg(feature = "eval-kubernetes")]
    #[test]
    fn configured_dind_requires_exact_verified_prepared_identity() {
        use aiperf_eval::execution::task::image::registry::{
            PREPARED_REGISTRY_IMAGES_SCHEMA, PreparedRegistryImageEntry,
        };
        use aiperf_eval::model::wire::image::ImagePlatform;
        use aiperf_eval::model::wire::image::RegistryImageIdentity;
        use sha2::{Digest as _, Sha256};

        let mut placement = placed(Path::new("prepared.json"))
            .sandbox
            .unwrap()
            .kubernetes
            .unwrap();
        let mut manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.into(),
            entries: Vec::new(),
        };
        assert!(prepared_dind(&placement, &manifest).unwrap().is_none());
        let config = r#"{"os":"linux","architecture":"amd64","config":{"WorkingDir":"/"}}"#;
        let config_digest = format!("sha256:{:x}", Sha256::digest(config.as_bytes()));
        let raw_manifest = serde_json::to_string(&serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": config_digest,
                "size": config.len()
            },
            "layers": []
        }))
        .unwrap();
        let identity = RegistryImageIdentity {
            schema: aiperf_eval::model::wire::image::REGISTRY_IMAGE_SCHEMA.into(),
            repository: "registry.example/eval/dind".into(),
            manifest_digest: format!("sha256:{:x}", Sha256::digest(raw_manifest.as_bytes())),
            config_digest,
            platform: ImagePlatform {
                os: "linux".into(),
                architecture: "amd64".into(),
                variant: None,
            },
        };
        placement.dind_image = Some(identity.clone());
        assert!(prepared_dind(&placement, &manifest).is_err());
        manifest.entries.push(PreparedRegistryImageEntry {
            authored_step_ordinal: None,
            task: "explicit-dind".into(),
            source_digest: aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
                b"source",
            ),
            normalized_package_digest:
                aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"package"),
            image: identity.clone(),
            manifest_json: raw_manifest,
            config_json: config.into(),
            verifier: None,
        });
        assert_eq!(
            prepared_dind(&placement, &manifest)
                .unwrap()
                .unwrap()
                .identity(),
            &identity
        );
        manifest.entries[0].image.repository = "registry.example/eval/other".into();
        assert!(prepared_dind(&placement, &manifest).is_err());
        manifest.entries[0].image = identity;
        manifest.entries[0].config_json = "{}".into();
        assert!(prepared_dind(&placement, &manifest).is_err());
    }

    /// One verified prepared registry entry written as the placement's input.
    #[cfg(feature = "eval-kubernetes")]
    fn write_prepared_images(path: &Path) {
        use aiperf_eval::execution::task::image::registry::{
            PREPARED_REGISTRY_IMAGES_SCHEMA, PreparedRegistryImageEntry,
        };
        use aiperf_eval::model::wire::image::{ImagePlatform, RegistryImageIdentity};
        use sha2::{Digest as _, Sha256};

        let config = r#"{"os":"linux","architecture":"amd64","config":{"WorkingDir":"/"}}"#;
        let config_digest = format!("sha256:{:x}", Sha256::digest(config.as_bytes()));
        let manifest_json = serde_json::to_string(&serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": config_digest,
                "size": config.len()
            },
            "layers": []
        }))
        .unwrap();
        let image = RegistryImageIdentity {
            schema: aiperf_eval::model::wire::image::REGISTRY_IMAGE_SCHEMA.into(),
            repository: "registry.example/eval/task".into(),
            manifest_digest: format!("sha256:{:x}", Sha256::digest(manifest_json.as_bytes())),
            config_digest,
            platform: ImagePlatform {
                os: "linux".into(),
                architecture: "amd64".into(),
                variant: None,
            },
        };
        let manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.into(),
            entries: vec![PreparedRegistryImageEntry {
                authored_step_ordinal: None,
                task: "explicit-task".into(),
                source_digest: aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
                    b"source",
                ),
                normalized_package_digest:
                    aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"package"),
                image,
                manifest_json,
                config_json: config.into(),
                verifier: None,
            }],
        };
        std::fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    }

    /// Writes a loopback kubeconfig naming only `context`.
    #[cfg(feature = "eval-kubernetes")]
    fn write_kubeconfig(path: &Path, context: &str) {
        std::fs::write(
            path,
            format!(
                r#"apiVersion: v1
kind: Config
current-context: {context}
contexts:
- name: {context}
  context: {{cluster: loopback, user: user}}
clusters:
- name: loopback
  cluster: {{server: "http://127.0.0.1:1"}}
users:
- name: user
  user: {{token: fixture-token}}
"#
            ),
        )
        .unwrap();
    }

    /// Run provider selection in an isolated child whose standard kubeconfig
    /// is `kubeconfig` and whose in-cluster service environment is present.
    /// Returns `None` in the parent once the child passed.
    #[cfg(feature = "eval-kubernetes")]
    fn selection_in_child(test: &str, kubeconfig: &Path) -> Option<Result<(), String>> {
        if aiperf_test_support::isolation::ran_in_child(
            test,
            &[
                ("KUBECONFIG", Some(kubeconfig.to_str().unwrap())),
                ("KUBERNETES_SERVICE_HOST", Some("10.0.0.1")),
                ("KUBERNETES_SERVICE_PORT", Some("443")),
            ],
        ) {
            return None;
        }
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let root = tempfile::tempdir().unwrap();
        let prepared = root.path().join("prepared.json");
        write_prepared_images(&prepared);
        Some(
            source(&placed(&prepared))
                .map(|_| ())
                .map_err(|error| format!("{error:#}")),
        )
    }

    /// Explicit policy: an unreadable standard kubeconfig is refused with no
    /// in-cluster fallback.
    #[cfg(feature = "eval-kubernetes")]
    #[test]
    fn kubernetes_selection_refuses_an_unreadable_kubeconfig_without_in_cluster_fallback() {
        let root = tempfile::tempdir().unwrap();
        let Some(outcome) = selection_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(
                    kubernetes_selection_refuses_an_unreadable_kubeconfig_without_in_cluster_fallback
                )
            ),
            &root.path().join("missing"),
        ) else {
            return;
        };
        let error = outcome.unwrap_err();
        assert!(
            error.starts_with("reading explicit eval kubeconfig: "),
            "{error}"
        );
        assert!(!error.contains("in-cluster"), "{error}");
    }

    /// Explicit policy: the placement's exact context is refused by name
    /// before any client exists; there is no current-context fallback.
    #[cfg(feature = "eval-kubernetes")]
    #[test]
    fn kubernetes_selection_refuses_an_absent_context_by_name() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("config");
        write_kubeconfig(&path, "other-context");
        let Some(outcome) = selection_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(kubernetes_selection_refuses_an_absent_context_by_name)
            ),
            &path,
        ) else {
            return;
        };
        assert_eq!(
            outcome.unwrap_err(),
            "sandbox.kubernetes.context is absent from kubeconfig; no current-context or Docker fallback is permitted"
        );
    }

    /// Explicit policy: the placement's exact context resolves.
    #[cfg(feature = "eval-kubernetes")]
    #[test]
    fn kubernetes_selection_resolves_the_explicit_context() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("config");
        write_kubeconfig(&path, "explicit-context");
        let Some(outcome) = selection_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(kubernetes_selection_resolves_the_explicit_context)
            ),
            &path,
        ) else {
            return;
        };
        if let Err(error) = outcome {
            assert!(!error.contains("explicit eval kube"), "{error}");
            assert!(
                !error.contains("explicit eval Kubernetes context"),
                "{error}"
            );
            assert!(!error.contains("absent from kubeconfig"), "{error}");
        }
    }

    #[cfg(not(feature = "eval-kubernetes"))]
    #[test]
    fn kubernetes_selection_reports_the_disabled_feature() {
        let Err(error) = source(&placed(Path::new("prepared.json"))) else {
            panic!("Kubernetes selection succeeded without eval-kubernetes");
        };
        assert_eq!(error.to_string(), KUBERNETES_FEATURE_DISABLED);
    }

    #[test]
    fn ordinary_documents_never_select_or_read_kubernetes_inputs() {
        let config = config();
        assert!(!is_kubernetes(&config));
        assert!(
            prepared_images(&config, Path::new("/nonexistent"))
                .unwrap()
                .is_none()
        );
        assert!(source(&config).is_err());
    }

    #[test]
    fn placement_paths_are_absolute_and_stable_for_resume() {
        let root = tempfile::tempdir().unwrap();
        let mut config = placed(Path::new("prepared.json"));
        super::super::run::absolutize_dataset_paths(&mut config, root.path()).unwrap();
        let path = config
            .sandbox
            .as_ref()
            .unwrap()
            .kubernetes
            .as_ref()
            .unwrap()
            .prepared_images
            .clone();
        assert_eq!(path, root.path().join("prepared.json"));
        super::super::run::absolutize_dataset_paths(&mut config, Path::new("/different")).unwrap();
        assert_eq!(
            config.sandbox.unwrap().kubernetes.unwrap().prepared_images,
            path
        );
    }

    #[test]
    fn malformed_registry_input_fails_before_authentication_or_provider_creation() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("prepared.json"), b"{}").unwrap();
        let config = placed(Path::new("prepared.json"));
        assert!(is_kubernetes(&config));
        assert!(prepared_images(&config, root.path()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn prepared_registry_reader_rejects_symlinks_and_nonregular_inputs() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("target.json"), b"{}").unwrap();
        std::os::unix::fs::symlink(
            root.path().join("target.json"),
            root.path().join("linked.json"),
        )
        .unwrap();
        assert!(prepared_images(&placed(Path::new("linked.json")), root.path()).is_err());
        assert!(prepared_images(&placed(Path::new(".")), root.path()).is_err());
    }
}
