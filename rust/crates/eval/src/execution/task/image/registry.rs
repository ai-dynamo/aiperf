// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit prepared registry manifests. No build, fetch or publication occurs here.

use std::collections::BTreeMap;

#[cfg(test)]
use crate::model::wire::image::ImagePlatform;
use crate::model::wire::image::RegistryImageIdentity;
use crate::model::wire::image::verify_registry_metadata;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{PreparedRegistryImage, TaskImage};
use crate::execution::task::harbor::BoundHarborTask;

/// Version of the explicit registry-backed task preparation manifest.
pub const PREPARED_REGISTRY_IMAGES_SCHEMA: &str = "aiperf.eval.prepared-registry-images/1";
/// Explicit authored-step associations; singleton `/1` entries remain byte-stable.
pub const PREPARED_REGISTRY_PROGRAM_IMAGES_SCHEMA: &str = "aiperf.eval.prepared-registry-images/2";

/// Explicit separately published images, bound to their immutable source inputs.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedRegistryImages {
    /// Package-wide [`PREPARED_REGISTRY_IMAGES_SCHEMA`] or explicit program schema.
    pub schema: String,
    /// Prepared entries; a selected task must match exactly one.
    pub entries: Vec<PreparedRegistryImageEntry>,
}

/// One immutable source package and its registry image.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedRegistryImageEntry {
    /// Exact selected task name (not an inferred registry basename).
    pub task: String,
    /// Original imported source identity.
    pub source_digest: ArtifactDigest,
    /// Normalized task package identity.
    pub normalized_package_digest: ArtifactDigest,
    /// Platform-specific registry manifest/config identity, never a Docker ID.
    pub image: RegistryImageIdentity,
    /// Original platform manifest JSON; raw bytes bind to `image.manifest_digest`.
    pub manifest_json: String,
    /// Original image config JSON; raw bytes bind to `image.config_digest`.
    pub config_json: String,
    /// Complete Separate verifier metadata, required even for an explicit root fallback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<PreparedRegistryVerifierEntry>,
    /// Original authored step; absent on package-wide entries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authored_step_ordinal: Option<usize>,
}

/// An independently prepared verifier's exact registry metadata.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedRegistryVerifierEntry {
    /// Original selected context identity, not an image-script hash.
    pub source_digest: ArtifactDigest,
    /// Authored verifier directory, or the default from the exact admitted config.
    pub workdir: String,
    /// This image's own reviewed or absent uv observation; false when unproven.
    pub uv_is_proven: bool,
    /// Platform-specific immutable verifier manifest/config identity.
    pub image: RegistryImageIdentity,
    /// Digest-verified platform manifest bytes.
    pub manifest_json: String,
    /// Digest-verified image configuration bytes.
    pub config_json: String,
}

impl std::fmt::Debug for PreparedRegistryVerifierEntry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedRegistryVerifierEntry")
            .field("image", &self.image)
            .field("manifest_bytes", &self.manifest_json.len())
            .field("config_bytes", &self.config_json.len())
            .finish()
    }
}

impl std::fmt::Debug for PreparedRegistryImageEntry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedRegistryImageEntry")
            .field("task", &self.task)
            .field("source_digest", &self.source_digest)
            .field("normalized_package_digest", &self.normalized_package_digest)
            .field("image", &self.image)
            .field("manifest_bytes", &self.manifest_json.len())
            .field("config_bytes", &self.config_json.len())
            .field("verifier", &self.verifier)
            .field("authored_step_ordinal", &self.authored_step_ordinal)
            .finish()
    }
}

/// Refused prepared image input. No untrusted image/config content is echoed.
#[derive(Debug, thiserror::Error)]
pub enum RegistryPreparationError {
    /// Unsupported schema, duplicate entries, missing members or source mismatch.
    #[error("prepared registry manifest does not exactly bind the selected task inputs: {0}")]
    Binding(&'static str),
    /// Invalid image identity shape.
    #[error(transparent)]
    Image(#[from] crate::model::wire::image::ImageIdentityError),
    /// The explicit preparation document cannot be decoded.
    #[error("prepared registry manifest is malformed")]
    Document,
}

impl PreparedRegistryImages {
    /// Every agent and independent verifier metadata tuple, without contacting a registry.
    pub fn image_metadata(&self) -> impl Iterator<Item = (&RegistryImageIdentity, &str, &str)> {
        self.entries.iter().flat_map(|entry| {
            std::iter::once((
                &entry.image,
                entry.manifest_json.as_str(),
                entry.config_json.as_str(),
            ))
            .chain(entry.verifier.iter().map(|image| {
                (
                    &image.image,
                    image.manifest_json.as_str(),
                    image.config_json.as_str(),
                )
            }))
        })
    }

    /// Decode strict authoring bytes without a corpus-size ceiling; no registry is contacted.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, RegistryPreparationError> {
        let manifest: Self =
            serde_json::from_slice(bytes).map_err(|_| RegistryPreparationError::Document)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validate the complete manifest, including entries not selected by this run.
    pub fn validate(&self) -> Result<(), RegistryPreparationError> {
        if !matches!(
            self.schema.as_str(),
            PREPARED_REGISTRY_IMAGES_SCHEMA | PREPARED_REGISTRY_PROGRAM_IMAGES_SCHEMA
        ) || self.entries.is_empty()
        {
            return Err(RegistryPreparationError::Binding("schema or entry count"));
        }
        let mut identities = BTreeMap::new();
        let mut steps: BTreeMap<_, Vec<&PreparedRegistryImageEntry>> = BTreeMap::new();
        for entry in &self.entries {
            if self.schema == PREPARED_REGISTRY_IMAGES_SCHEMA
                && entry.authored_step_ordinal.is_some()
            {
                return Err(RegistryPreparationError::Binding(
                    "authored steps require program image schema",
                ));
            }
            if !crate::model::wire::task::identity::is_safe_task_name(&entry.task) {
                return Err(RegistryPreparationError::Binding("invalid task name"));
            }
            let key = (
                &entry.task,
                entry.source_digest.as_str(),
                entry.normalized_package_digest.as_str(),
                entry.authored_step_ordinal,
            );
            let digest = entry.entry_sha256()?;
            let previous = identities.insert(key, digest.clone());
            if previous
                .as_ref()
                .is_some_and(|previous| previous != &digest)
            {
                return Err(RegistryPreparationError::Binding(
                    "conflicting images for the same source package",
                ));
            }
            if let Some(ordinal) = entry.authored_step_ordinal {
                let rows = steps
                    .entry((
                        entry.task.as_str(),
                        entry.source_digest.as_str(),
                        entry.normalized_package_digest.as_str(),
                    ))
                    .or_default();
                if previous.is_none() {
                    if ordinal != rows.len()
                        || rows.first().is_some_and(|first| {
                            first.image != entry.image
                                || first.manifest_json != entry.manifest_json
                                || first.config_json != entry.config_json
                        })
                    {
                        return Err(RegistryPreparationError::Binding(
                            "step order, coverage or Agent image differs",
                        ));
                    }
                    rows.push(entry);
                }
            }
            verify_registry_metadata(
                &entry.image,
                entry.manifest_json.as_bytes(),
                entry.config_json.as_bytes(),
            )?;
            if let Some(verifier) = &entry.verifier {
                let workdir = super::workdir::validate(verifier.workdir.clone())
                    .map_err(|_| RegistryPreparationError::Binding("invalid verifier workdir"))?;
                if workdir != verifier.workdir {
                    return Err(RegistryPreparationError::Binding(
                        "verifier workdir must be canonical",
                    ));
                }
                verify_registry_metadata(
                    &verifier.image,
                    verifier.manifest_json.as_bytes(),
                    verifier.config_json.as_bytes(),
                )?;
            }
        }
        Ok(())
    }
}

impl PreparedRegistryImageEntry {
    /// Stable SHA-256 of the canonical typed entry; binds image and task inputs.
    pub fn entry_sha256(&self) -> Result<String, RegistryPreparationError> {
        let bytes = serde_json::to_vec(self).map_err(|_| RegistryPreparationError::Document)?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}

fn validate_image_override(
    task: &BoundHarborTask,
    entry: &PreparedRegistryImageEntry,
) -> Result<(), RegistryPreparationError> {
    if task
        .openlab_image_pin()
        .or(task.inputs.image_override())
        .is_some_and(|image| image != entry.image.image_reference())
    {
        return Err(RegistryPreparationError::Binding(
            "explicit image pin does not match the selected registry manifest",
        ));
    }
    Ok(())
}

/// Validates every existing selected entry against an explicit task image pin.
/// Missing entries are left to the caller's publication or attachment policy.
pub fn validate_registry_image_overrides(
    tasks: &[BoundHarborTask],
    manifest: &PreparedRegistryImages,
) -> Result<(), RegistryPreparationError> {
    // Persisted documents are validated by `from_slice` and final attachment.
    // The lazy publisher's in-memory accumulator is legitimately empty before
    // its first publication and must not be subjected to that persisted shape.
    for task in tasks {
        for entry in manifest.entries.iter().filter(|entry| {
            entry.task == task.manifest.name
                && entry.source_digest == task.manifest.source_digest
                && entry.normalized_package_digest == task.manifest.normalized_package_digest
                && entry
                    .authored_step_ordinal
                    .is_none_or(|ordinal| ordinal == task.original_step().ordinal())
        }) {
            validate_image_override(task, entry)?;
        }
    }
    Ok(())
}

/// Bind the entire selected corpus atomically. A missing or mismatched task is
/// refused before any task is changed; no silent filtering or local build fallback.
/// Additional prepared entries may support other explicit selections from the lock.
pub fn attach_registry_images(
    tasks: &mut [BoundHarborTask],
    manifest: &PreparedRegistryImages,
) -> Result<(), RegistryPreparationError> {
    manifest.validate()?;
    if tasks.is_empty() {
        return Err(RegistryPreparationError::Binding("empty selection"));
    }
    if !crate::execution::task::selection::has_complete_image_binding_order(
        &tasks.iter().collect::<Vec<_>>(),
    ) {
        return Err(RegistryPreparationError::Binding(
            "incomplete or reordered original step bindings",
        ));
    }
    let entries: BTreeMap<_, _> = manifest
        .entries
        .iter()
        .map(|entry| {
            (
                (
                    entry.task.as_str(),
                    entry.source_digest.as_str(),
                    entry.normalized_package_digest.as_str(),
                    entry.authored_step_ordinal,
                ),
                entry,
            )
        })
        .collect();
    let mut explicit_counts = BTreeMap::new();
    for (name, source, package, ordinal) in entries.keys() {
        if ordinal.is_some() {
            *explicit_counts
                .entry((*name, *source, *package))
                .or_insert(0_usize) += 1;
        }
    }
    let prepared = tasks
        .iter()
        .map(|task| {
            let explicit_count = explicit_counts
                .get(&(
                    task.manifest.name.as_str(),
                    task.manifest.source_digest.as_str(),
                    task.manifest.normalized_package_digest.as_str(),
                ))
                .copied()
                .unwrap_or(0);
            let ordinal = if explicit_count == 0 {
                if !crate::execution::task::selection::has_equivalent_program_verifier_sources(task)
                {
                    return Err(RegistryPreparationError::Binding(
                        "package-wide verifier image source differs between original steps",
                    ));
                }
                None
            } else {
                let expected = task.imported().map_or(1, |imported| {
                    imported.package.execution_plan().steps().len()
                });
                if explicit_count != expected {
                    return Err(RegistryPreparationError::Binding(
                        "selected program image coverage differs",
                    ));
                }
                Some(task.original_step().ordinal())
            };
            let entry = entries
                .get(&(
                    task.manifest.name.as_str(),
                    task.manifest.source_digest.as_str(),
                    task.manifest.normalized_package_digest.as_str(),
                    ordinal,
                ))
                .ok_or(RegistryPreparationError::Binding(
                    "selected task has no prepared registry image",
                ))?;
            if entry.source_digest != task.manifest.source_digest
                || entry.normalized_package_digest != task.manifest.normalized_package_digest
            {
                return Err(RegistryPreparationError::Binding(
                    "selected task source/package identity differs",
                ));
            }
            validate_image_override(task, entry)?;
            let entry_sha256 = entry.entry_sha256()?;
            let root = PreparedRegistryImage {
                identity: entry.image.clone(),
                manifest_json: entry.manifest_json.clone(),
                config_json: entry.config_json.clone(),
                entry_sha256,
                uv_is_proven: false,
            };
            let verifier = match task.verifier.as_ref() {
                None => {
                    if entry.verifier.is_some() {
                        return Err(RegistryPreparationError::Binding(
                            "verifier image supplied for a shared task",
                        ));
                    }
                    None
                }
                Some(verifier) => {
                    let image = entry
                        .verifier
                        .as_ref()
                        .filter(|image| image.source_digest == verifier.source_digest)
                        .ok_or(RegistryPreparationError::Binding(
                            "Separate verifier source preparation is missing or differs",
                        ))?;
                    if verifier.definition.is_none()
                        && task
                            .openlab_image_pin()
                            .is_some_and(|pin| pin != image.image.image_reference())
                    {
                        return Err(RegistryPreparationError::Binding(
                            "Open Lab inherited verifier image differs from the descriptor pin",
                        ));
                    }
                    let workdir = match &verifier.workdir {
                        Some(workdir) => super::workdir::validate(workdir.clone()),
                        None => super::workdir::registry_workdir(&image.config_json),
                    }
                    .map_err(|_| {
                        RegistryPreparationError::Binding("verifier workdir is invalid")
                    })?;
                    if workdir != image.workdir {
                        return Err(RegistryPreparationError::Binding(
                            "verifier workdir differs from authored or image configuration",
                        ));
                    }
                    Some((
                        PreparedRegistryImage {
                            identity: image.image.clone(),
                            manifest_json: image.manifest_json.clone(),
                            config_json: image.config_json.clone(),
                            entry_sha256: root.entry_sha256.clone(),
                            uv_is_proven: image.uv_is_proven,
                        },
                        workdir,
                    ))
                }
            };
            Ok((root, verifier))
        })
        .collect::<Result<Vec<_>, RegistryPreparationError>>()?;
    for (task, (image, verifier_image)) in tasks.iter_mut().zip(prepared) {
        task.image = TaskImage::Registry(image);
        if let (Some(verifier), Some((image, workdir))) = (task.verifier.as_mut(), verifier_image) {
            verifier.image = None;
            verifier.registry_image = Some(image);
            verifier.workdir = Some(workdir);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn metadata() -> (RegistryImageIdentity, Vec<u8>, Vec<u8>) {
        metadata_from_config(br#"{"os":"linux","architecture":"amd64","config":{}}"#.to_vec())
    }

    fn metadata_from_config(config: Vec<u8>) -> (RegistryImageIdentity, Vec<u8>, Vec<u8>) {
        let config_digest = format!("sha256:{:x}", Sha256::digest(&config));
        let manifest = serde_json::to_vec(&serde_json::json!({"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json",
            "config":{"mediaType":"application/vnd.oci.image.config.v1+json","digest":config_digest,"size":config.len()},"layers":[]})).unwrap();
        let identity = RegistryImageIdentity {
            schema: crate::model::wire::image::REGISTRY_IMAGE_SCHEMA.to_owned(),
            repository: "registry.example/tasks/gold".to_owned(),
            manifest_digest: format!("sha256:{:x}", Sha256::digest(&manifest)),
            config_digest,
            platform: ImagePlatform {
                os: "linux".to_owned(),
                architecture: "amd64".to_owned(),
                variant: None,
            },
        };
        (identity, manifest, config)
    }

    fn task(name: &str) -> BoundHarborTask {
        use crate::execution::task::harbor::TaskManifest;
        use crate::model::wire::policy::PhaseNetwork;
        let digest = ArtifactDigest::from_bytes(name.as_bytes());
        BoundHarborTask::synthetic(
            TaskManifest {
                name: name.to_owned(),
                ordinal: 0,
                dataset_name: "dataset".to_owned(),
                lock_sha256: "lock".to_owned(),
                selection_sha256: "selection".to_owned(),
                harbor_sha256: "harbor".to_owned(),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/testbed".to_owned(),
                user: None,
                verifier_user: None,
                environment: BTreeMap::new(),
                verifier_environment: BTreeMap::new(),
                resources: None,
                agent_network: PhaseNetwork::Public,
                verifier_network: PhaseNetwork::Public,
                agent_timeout: None,
                verifier_timeout: None,
            },
            "instruction",
            tempfile::tempdir().unwrap(),
        )
    }

    fn entry(task: &BoundHarborTask) -> PreparedRegistryImageEntry {
        let (image, manifest, config) = metadata();
        PreparedRegistryImageEntry {
            authored_step_ordinal: None,
            task: task.manifest.name.clone(),
            source_digest: task.manifest.source_digest.clone(),
            normalized_package_digest: task.manifest.normalized_package_digest.clone(),
            image,
            manifest_json: String::from_utf8(manifest).unwrap(),
            config_json: String::from_utf8(config).unwrap(),
            verifier: None,
        }
    }

    fn program_tasks(same_verifier: bool) -> Vec<BoundHarborTask> {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        std::fs::write(root.path().join("instruction.md"), "Root").unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        let mut config = "schema_version = '1.0'\nmulti_step_reward_strategy = 'mean'\n[environment]\ndocker_image = 'agent:source'\nworkdir = '/work'\n".to_owned();
        for ordinal in 0..2 {
            let path = root.path().join(format!("steps/step-{ordinal}"));
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("instruction.md"), format!("Step {ordinal}")).unwrap();
            let source = if same_verifier { 0 } else { ordinal };
            if !same_verifier {
                std::fs::create_dir(path.join("tests")).unwrap();
                std::fs::write(
                    path.join("tests/source-marker"),
                    format!("private-source-{ordinal}"),
                )
                .unwrap();
            }
            config.push_str(&format!("[[steps]]\nname = 'step-{ordinal}'\n[steps.verifier]\nenvironment_mode = 'separate'\n[steps.verifier.environment]\ndocker_image = 'checker:{source}'\nworkdir = '/checker-{source}'\n"));
        }
        std::fs::write(root.path().join("task.toml"), config).unwrap();
        let imported = crate::source::import::HarborImporter::new(
            &crate::source::import::NativeSourceAcquirer,
        )
        .import(&crate::source::import::HarborSource::local(root.path().to_string_lossy()).unwrap())
        .unwrap();
        let identity = crate::execution::task::source_identity::TaskSourceIdentity::from_package(
            &imported, "program",
        );
        crate::execution::task::harbor::OriginalHarborTask::materialize(imported)
            .unwrap()
            .bind_step(identity, 0, None)
            .unwrap()
            .into_program_bindings()
            .unwrap()
    }

    fn program_entry(task: &BoundHarborTask) -> PreparedRegistryImageEntry {
        let mut row = entry(task);
        row.authored_step_ordinal = Some(task.original_step().ordinal());
        let binding = task.verifier.as_ref().unwrap();
        let (mut image, manifest, config) = metadata();
        image.repository = format!(
            "registry.example/checker/step-{}",
            task.original_step().ordinal()
        );
        row.verifier = Some(PreparedRegistryVerifierEntry {
            source_digest: binding.source_digest.clone(),
            workdir: binding.workdir.clone().unwrap(),
            uv_is_proven: true,
            image,
            manifest_json: String::from_utf8(manifest).unwrap(),
            config_json: String::from_utf8(config).unwrap(),
        });
        row
    }

    #[test]
    fn registry_attachment_binds_an_image_override_to_the_exact_manifest() {
        let manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.into(),
            entries: vec![entry(&task("root"))],
        };
        let pin = manifest.entries[0].image.image_reference();
        let mut matching = [task("root")];
        matching[0].set_image_override(Some(pin));
        attach_registry_images(&mut matching, &manifest).unwrap();
        assert!(matches!(matching[0].image, TaskImage::Registry(_)));

        let mut mismatching = [task("root")];
        mismatching[0].set_image_override(Some(
            "registry.example/tasks/other@sha256:0000000000000000000000000000000000000000000000000000000000000000"
                .into(),
        ));
        assert!(attach_registry_images(&mut mismatching, &manifest).is_err());
        assert!(matches!(mismatching[0].image, TaskImage::Build));

        let mut openlab = [task("root")];
        openlab[0].set_openlab_image_pin(manifest.entries[0].image.image_reference());
        validate_registry_image_overrides(&openlab, &manifest).unwrap();
        attach_registry_images(&mut openlab, &manifest).unwrap();
        assert!(matches!(openlab[0].image, TaskImage::Registry(_)));
        openlab[0].set_openlab_image_pin(format!(
            "registry.example/tasks/other@sha256:{}",
            "0".repeat(64)
        ));
        assert!(validate_registry_image_overrides(&openlab, &manifest).is_err());
    }

    #[test]
    fn openlab_registry_inherited_verifier_must_use_descriptor_pin() {
        let (_root, config) = crate::execution::task::openlab::tests::live_fixture();
        let bound = crate::execution::task::openlab::bind(&config, Path::new("/")).unwrap();
        let mut row = entry(&bound.tasks[0]);
        row.image.repository = "docker.io/library/alpine".into();
        let pin = row.image.image_reference();
        let verifier = bound.tasks[0].verifier.as_ref().unwrap();
        assert!(verifier.definition.is_none());
        row.verifier = Some(PreparedRegistryVerifierEntry {
            source_digest: verifier.source_digest.clone(),
            workdir: verifier.workdir.clone().unwrap(),
            uv_is_proven: false,
            image: row.image.clone(),
            manifest_json: row.manifest_json.clone(),
            config_json: row.config_json.clone(),
        });
        let manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.into(),
            entries: vec![row],
        };

        let mut matching = bound.tasks.clone();
        matching[0].set_openlab_image_pin(pin.clone());
        attach_registry_images(&mut matching, &manifest).unwrap();
        assert_eq!(
            matching[0].verifier_image_reference().as_deref(),
            Some(pin.as_str())
        );

        let mut mismatching = bound.tasks;
        mismatching[0].set_openlab_image_pin(pin);
        let mut mismatched_manifest = manifest;
        mismatched_manifest.entries[0]
            .verifier
            .as_mut()
            .unwrap()
            .image
            .repository = "docker.io/library/other".into();
        assert!(attach_registry_images(&mut mismatching, &mismatched_manifest).is_err());
    }

    #[test]
    fn program_registry_roundtrip_preserves_each_original_source_and_own_row_digest() {
        let mut tasks = program_tasks(false);
        let manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_PROGRAM_IMAGES_SCHEMA.into(),
            entries: tasks.iter().map(program_entry).collect(),
        };
        let bytes = serde_json::to_vec(&manifest).unwrap();
        let manifest = PreparedRegistryImages::from_slice(&bytes).unwrap();
        assert_eq!(serde_json::to_vec(&manifest).unwrap(), bytes);
        assert_eq!(manifest.image_metadata().count(), 4);
        assert_ne!(
            manifest.entries[0].verifier.as_ref().unwrap().source_digest,
            manifest.entries[1].verifier.as_ref().unwrap().source_digest
        );
        attach_registry_images(&mut tasks, &manifest).unwrap();
        for (task, row) in tasks.iter().zip(&manifest.entries) {
            let TaskImage::Registry(agent) = &task.image else {
                panic!("prepared Agent")
            };
            let verifier = task.verifier.as_ref().unwrap();
            assert_eq!(agent.identity, manifest.entries[0].image);
            assert_eq!(agent.entry_sha256, row.entry_sha256().unwrap());
            assert_eq!(
                verifier.registry_image.as_ref().unwrap().entry_sha256,
                agent.entry_sha256
            );
            assert_eq!(
                verifier.workdir.as_ref().unwrap(),
                &row.verifier.as_ref().unwrap().workdir
            );
        }
    }

    #[test]
    fn program_registry_refuses_partial_foreign_reordered_and_conflicting_images_atomically() {
        let mut tasks = program_tasks(false);
        let manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_PROGRAM_IMAGES_SCHEMA.into(),
            entries: tasks.iter().map(program_entry).collect(),
        };
        let mut duplicate = manifest.clone();
        duplicate.entries.push(duplicate.entries[0].clone());
        duplicate.validate().unwrap();
        let mut conflicting = duplicate.clone();
        conflicting.entries[2]
            .verifier
            .as_mut()
            .unwrap()
            .uv_is_proven = false;
        let mut missing = manifest.clone();
        missing.entries.pop();
        let mut reordered = manifest.clone();
        reordered.entries.swap(0, 1);
        let mut foreign = manifest.clone();
        foreign.entries[1].authored_step_ordinal = Some(2);
        let mut source = manifest.clone();
        source.entries[1].verifier.as_mut().unwrap().source_digest =
            ArtifactDigest::from_bytes(b"foreign");
        let mut different_agent = manifest.clone();
        let (image, raw_manifest, config) = metadata_from_config(
            br#"{"os":"linux","architecture":"amd64","config":{"WorkingDir":"/changed"}}"#.to_vec(),
        );
        different_agent.entries[1].image = image;
        different_agent.entries[1].manifest_json = String::from_utf8(raw_manifest).unwrap();
        different_agent.entries[1].config_json = String::from_utf8(config).unwrap();
        assert_eq!(
            different_agent.entries[0].image.repository,
            different_agent.entries[1].image.repository
        );
        for invalid in [
            conflicting,
            missing,
            reordered,
            foreign,
            source,
            different_agent,
        ] {
            assert!(attach_registry_images(&mut tasks, &invalid).is_err());
            assert!(
                tasks
                    .iter()
                    .all(|task| matches!(task.image, TaskImage::Build))
            );
        }
        tasks.swap(0, 1);
        assert!(attach_registry_images(&mut tasks, &manifest).is_err());
    }

    #[test]
    fn package_wide_registry_row_is_reused_only_for_equivalent_original_verifiers() {
        let mut tasks = program_tasks(true);
        let mut original = program_entry(&tasks[0]);
        original.authored_step_ordinal = None;
        let bytes = serde_json::to_vec(&original).unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains("authored_step_ordinal"));
        let mut explicit = original.clone();
        explicit.authored_step_ordinal = Some(0);
        assert_ne!(
            original.entry_sha256().unwrap(),
            explicit.entry_sha256().unwrap()
        );
        let digest = original.entry_sha256().unwrap();
        let manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.into(),
            entries: vec![original],
        };
        attach_registry_images(&mut tasks, &manifest).unwrap();
        assert!(tasks.iter().all(
            |task| matches!(&task.image, TaskImage::Registry(image) if image.entry_sha256 == digest)
        ));
        let mut different = program_tasks(false);
        let mut old = program_entry(&different[0]);
        old.authored_step_ordinal = None;
        assert!(
            attach_registry_images(
                &mut different,
                &PreparedRegistryImages {
                    schema: PREPARED_REGISTRY_IMAGES_SCHEMA.into(),
                    entries: vec![old]
                }
            )
            .is_err()
        );
    }

    fn task_with_verifier(private_definition: bool) -> BoundHarborTask {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("environment")).unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        let verifier = if private_definition {
            "[verifier.environment]\ndocker_image = 'checker:source'\n"
        } else {
            "[verifier]\nenvironment_mode = 'separate'\n"
        };
        std::fs::write(
            root.path().join("task.toml"),
            format!(
                "schema_version = '1.0'\n[environment]\ndocker_image = 'agent:source'\n{verifier}"
            ),
        )
        .unwrap();
        std::fs::write(root.path().join("instruction.md"), "Fix it.").unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        let imported = crate::source::import::HarborImporter::new(
            &crate::source::import::NativeSourceAcquirer,
        )
        .import(
            &crate::source::import::HarborSource::local(root.path().to_string_lossy().into_owned())
                .unwrap(),
        )
        .unwrap();
        BoundHarborTask::bind_package(&imported, "fixture", None).unwrap()
    }

    #[test]
    fn separate_verifier_registry_binding_is_required_atomic_and_source_exact() {
        for private_definition in [false, true] {
            let mut tasks = [task_with_verifier(private_definition)];
            let mut manifest = PreparedRegistryImages {
                schema: PREPARED_REGISTRY_IMAGES_SCHEMA.into(),
                entries: vec![entry(&tasks[0])],
            };
            assert!(attach_registry_images(&mut tasks, &manifest).is_err());
            assert!(matches!(tasks[0].image, TaskImage::Build));
            let binding = tasks[0].verifier.as_ref().unwrap();
            let (mut image, raw_manifest, config) = metadata();
            image.repository = "registry.example/tasks/private-checker".into();
            let mut verifier = PreparedRegistryVerifierEntry {
                source_digest: ArtifactDigest::from_bytes(b"wrong-context"),
                workdir: "/".into(),
                uv_is_proven: false,
                image,
                manifest_json: String::from_utf8(raw_manifest).unwrap(),
                config_json: String::from_utf8(config).unwrap(),
            };
            let source_digest = binding.source_digest.clone();
            manifest.entries[0].verifier = Some(verifier.clone());
            assert!(attach_registry_images(&mut tasks, &manifest).is_err());
            assert!(tasks[0].verifier.as_ref().unwrap().image.is_none());
            assert!(tasks[0].verifier.as_ref().unwrap().registry_image.is_none());
            verifier.source_digest = source_digest;
            manifest.entries[0].verifier = Some(verifier);
            let mut wrong_workdir = manifest.clone();
            wrong_workdir.entries[0].verifier.as_mut().unwrap().workdir =
                "/not-the-image-default".into();
            assert!(attach_registry_images(&mut tasks, &wrong_workdir).is_err());
            assert!(matches!(tasks[0].image, TaskImage::Build));
            let mut corrupt = manifest.clone();
            corrupt.entries[0]
                .verifier
                .as_mut()
                .unwrap()
                .config_json
                .push(' ');
            assert!(
                PreparedRegistryImages::from_slice(&serde_json::to_vec(&corrupt).unwrap()).is_err()
            );
            assert!(matches!(tasks[0].image, TaskImage::Build));
            attach_registry_images(&mut tasks, &manifest).unwrap();
            let TaskImage::Registry(agent) = &tasks[0].image else {
                panic!("agent binding");
            };
            let checker = tasks[0]
                .verifier
                .as_ref()
                .unwrap()
                .registry_image
                .as_ref()
                .unwrap();
            assert_ne!(agent.identity, checker.identity);
            assert_eq!(agent.entry_sha256, checker.entry_sha256);
            assert_eq!(manifest.image_metadata().count(), 2);
            assert!(!format!("{manifest:?}").contains("mediaType"));
        }
    }

    #[test]
    fn agent_only_registry_serialization_omits_verifier_extension() {
        let entry = entry(&task("one"));
        let bytes = serde_json::to_vec(&entry).unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains("\"verifier\""));
        // The original six-field canonical shape, independent of new DTO fields.
        let original = format!(
            r#"{{"task":{},"source_digest":{},"normalized_package_digest":{},"image":{},"manifest_json":{},"config_json":{}}}"#,
            serde_json::to_string(&entry.task).unwrap(),
            serde_json::to_string(&entry.source_digest).unwrap(),
            serde_json::to_string(&entry.normalized_package_digest).unwrap(),
            serde_json::to_string(&entry.image).unwrap(),
            serde_json::to_string(&entry.manifest_json).unwrap(),
            serde_json::to_string(&entry.config_json).unwrap()
        );
        assert_eq!(bytes, original.as_bytes());
        assert_eq!(
            entry.entry_sha256().unwrap(),
            format!("{:x}", Sha256::digest(original.as_bytes()))
        );
        let decoded: PreparedRegistryImageEntry = serde_json::from_slice(&bytes).unwrap();
        assert!(decoded.verifier.is_none());
        assert_eq!(
            entry.entry_sha256().unwrap(),
            decoded.entry_sha256().unwrap()
        );
    }

    #[test]
    fn image_workdir_uses_verified_registry_config_without_a_daemon() {
        for (workdir, expected) in [
            ("/app", Some("/app")),
            ("", Some("/")),
            ("relative", None),
            ("/app/../other", None),
        ] {
            let mut tasks = [task("one")];
            tasks[0].image_workdir_pending = true;
            tasks[0].manifest.workdir.clear();
            let config = serde_json::to_vec(&serde_json::json!({
                "os": "linux", "architecture": "amd64", "config": {"WorkingDir": workdir}
            }))
            .unwrap();
            let (image, manifest_json, config_json) = metadata_from_config(config);
            let manifest = PreparedRegistryImages {
                schema: PREPARED_REGISTRY_IMAGES_SCHEMA.to_owned(),
                entries: vec![PreparedRegistryImageEntry {
                    image,
                    manifest_json: String::from_utf8(manifest_json).unwrap(),
                    config_json: String::from_utf8(config_json).unwrap(),
                    ..entry(&tasks[0])
                }],
            };
            attach_registry_images(&mut tasks, &manifest).unwrap();
            let result = crate::execution::task::image::workdir::resolve(&mut tasks[0], None);
            if let Some(expected) = expected {
                result.unwrap();
                assert_eq!(tasks[0].manifest.workdir, expected);
                assert!(!tasks[0].image_workdir_pending);
                assert!(matches!(tasks[0].image, TaskImage::Registry(_)));
                assert!(tasks[0].inputs.image_override().is_none());
            } else {
                assert!(result.is_err());
                assert!(tasks[0].manifest.workdir.is_empty());
                assert!(tasks[0].image_workdir_pending);
            }
        }
    }

    #[test]
    fn image_workdir_rejects_substituted_registry_configuration() {
        let mut tasks = [task("one")];
        tasks[0].image_workdir_pending = true;
        let manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.to_owned(),
            entries: vec![entry(&tasks[0])],
        };
        attach_registry_images(&mut tasks, &manifest).unwrap();
        if let TaskImage::Registry(image) = &mut tasks[0].image {
            image.config_json.push(' ');
        }
        assert!(crate::execution::task::image::workdir::resolve(&mut tasks[0], None).is_err());
        assert!(tasks[0].image_workdir_pending);
    }

    #[test]
    fn corpus_admission_is_atomic_and_never_omits_a_selected_task() {
        let mut tasks = [task("one"), task("two")];
        let mut manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.to_owned(),
            entries: vec![entry(&tasks[0])],
        };
        assert!(attach_registry_images(&mut tasks, &manifest).is_err());
        assert!(
            tasks
                .iter()
                .all(|task| matches!(task.image, TaskImage::Build))
        );
        let mut wrong = entry(&tasks[1]);
        wrong.source_digest = ArtifactDigest::from_bytes(b"other");
        manifest.entries.push(wrong);
        assert!(attach_registry_images(&mut tasks, &manifest).is_err());
        assert!(
            tasks
                .iter()
                .all(|task| matches!(task.image, TaskImage::Build))
        );
        manifest.entries[1] = entry(&tasks[1]);
        attach_registry_images(&mut tasks, &manifest).unwrap();
        for (task, entry) in tasks.iter().zip(&manifest.entries) {
            let TaskImage::Registry(prepared) = &task.image else {
                panic!("registry binding lost")
            };
            assert_eq!(prepared.identity, entry.image);
            assert_eq!(prepared.entry_sha256, entry.entry_sha256().unwrap());
            assert!(!prepared.uv_is_proven);
        }
    }

    #[test]
    fn prepared_manifests_have_no_fixed_byte_or_member_count_ceiling() {
        let manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.to_owned(),
            entries: vec![entry(&task("shared")); 10_001],
        };
        let mut bytes = vec![b' '; 16 * 1024 * 1024 + 1];
        bytes.extend_from_slice(&serde_json::to_vec(&manifest).unwrap());
        let decoded = PreparedRegistryImages::from_slice(&bytes).unwrap();
        assert_eq!(decoded.entries.len(), 10_001);
    }

    #[test]
    fn duplicate_task_names_bind_distinct_sources_and_reuse_identical_source_images() {
        let mut tasks = [task("shared"), task("shared"), task("shared")];
        tasks[1].manifest.ordinal = 1;
        tasks[1].manifest.source_digest = ArtifactDigest::from_bytes(b"different source");
        tasks[1].manifest.normalized_package_digest =
            ArtifactDigest::from_bytes(b"different package");
        tasks[2].manifest.ordinal = 2;
        let manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.to_owned(),
            entries: vec![entry(&tasks[0]), entry(&tasks[1]), entry(&tasks[0])],
        };
        attach_registry_images(&mut tasks, &manifest).unwrap();
        let digests: Vec<_> = tasks
            .iter()
            .map(|task| match &task.image {
                TaskImage::Registry(image) => image.entry_sha256.clone(),
                _ => panic!("registry binding lost"),
            })
            .collect();
        assert_eq!(digests[0], digests[2]);
        assert_ne!(digests[0], digests[1]);
        assert!(tasks.iter().all(|task| task.manifest.name == "shared"));
        let mut ambiguous = manifest;
        ambiguous.entries[2].manifest_json.push(' ');
        assert!(ambiguous.validate().is_err());
    }

    #[test]
    fn platform_index_and_wrong_config_descriptor_are_refused() {
        let (mut identity, manifest, config) = metadata();
        let mut value: serde_json::Value = serde_json::from_slice(&manifest).unwrap();
        value["mediaType"] = "application/vnd.oci.image.index.v1+json".into();
        let index = serde_json::to_vec(&value).unwrap();
        identity.manifest_digest = format!("sha256:{:x}", Sha256::digest(&index));
        assert!(verify_registry_metadata(&identity, &index, &config).is_err());
        value["mediaType"] = "application/vnd.oci.image.manifest.v1+json".into();
        value["config"]["size"] = 1.into();
        let wrong = serde_json::to_vec(&value).unwrap();
        identity.manifest_digest = format!("sha256:{:x}", Sha256::digest(&wrong));
        assert!(verify_registry_metadata(&identity, &wrong, &config).is_err());
    }

    #[test]
    fn metadata_binds_manifest_config_and_platform_without_docker_id_confusion() {
        let (identity, manifest, config) = metadata();
        verify_registry_metadata(&identity, &manifest, &config).unwrap();
        let mut bad = identity.clone();
        bad.manifest_digest = bad.config_digest.clone();
        assert!(verify_registry_metadata(&bad, &manifest, &config).is_err());
        bad = identity.clone();
        bad.platform.architecture = "arm64".to_owned();
        assert!(verify_registry_metadata(&bad, &manifest, &config).is_err());
        assert!(verify_registry_metadata(&identity, &config, &config).is_err());
        let mut corrupt = config;
        corrupt.push(b' ');
        assert!(verify_registry_metadata(&identity, &manifest, &corrupt).is_err());
    }

    #[test]
    fn raw_registry_metadata_is_not_debug_output() {
        let mut entry = entry(&task("gold"));
        entry.config_json = "IMAGE_CONFIG_CREDENTIAL_CANARY".to_owned();
        entry.manifest_json = "RAW_MANIFEST_CANARY".to_owned();
        let prepared = PreparedRegistryImage {
            identity: entry.image.clone(),
            manifest_json: entry.manifest_json.clone(),
            config_json: entry.config_json.clone(),
            entry_sha256: "a".repeat(64),
            uv_is_proven: false,
        };
        for debug in [
            format!("{entry:?}"),
            format!("{:?}", TaskImage::Registry(prepared)),
        ] {
            assert!(!debug.contains("IMAGE_CONFIG_CREDENTIAL_CANARY"));
            assert!(!debug.contains("RAW_MANIFEST_CANARY"));
            assert!(debug.contains("config_bytes"));
        }
    }

    #[test]
    fn explicit_manifest_is_versioned_and_strict() {
        let (image, raw_manifest, config) = metadata();
        let entry = PreparedRegistryImageEntry {
            authored_step_ordinal: None,
            task: "gold".to_owned(),
            source_digest: ArtifactDigest::from_bytes(b"source"),
            normalized_package_digest: ArtifactDigest::from_bytes(b"package"),
            image,
            manifest_json: String::from_utf8(raw_manifest).unwrap(),
            config_json: String::from_utf8(config).unwrap(),
            verifier: None,
        };
        let mut manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.to_owned(),
            entries: vec![entry.clone()],
        };
        let raw = serde_json::to_vec(&manifest).unwrap();
        PreparedRegistryImages::from_slice(&raw).unwrap();
        let mut value: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        value["entries"][0]["image_id"] = "sha256:local".into();
        assert!(PreparedRegistryImages::from_slice(&serde_json::to_vec(&value).unwrap()).is_err());
        manifest.entries.push(entry.clone());
        manifest.validate().unwrap();
        PreparedRegistryImages::from_slice(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        let mut conflicting = entry.clone();
        conflicting.image.repository = "registry.example/tasks/other".to_owned();
        // Both qualified image authorities are individually valid; their shared
        // source/package tuple cannot silently choose one over the other.
        verify_registry_metadata(
            &conflicting.image,
            conflicting.manifest_json.as_bytes(),
            conflicting.config_json.as_bytes(),
        )
        .unwrap();
        manifest.entries[1] = conflicting;
        assert!(matches!(
            manifest.validate(),
            Err(RegistryPreparationError::Binding(
                "conflicting images for the same source package"
            ))
        ));
        assert!(
            PreparedRegistryImages::from_slice(&serde_json::to_vec(&manifest).unwrap()).is_err()
        );
        manifest.entries.pop();
        manifest.schema = "aiperf.eval.image/2".to_owned();
        assert!(manifest.validate().is_err());
        let mut changed = entry.clone();
        changed.image.config_digest = format!("sha256:{}", "e".repeat(64));
        assert_ne!(
            entry.entry_sha256().unwrap(),
            changed.entry_sha256().unwrap()
        );
    }
    #[test]
    fn independent_registry_verifier_requires_its_own_metadata_and_resolves_its_workdir() {
        use crate::execution::task::harbor::BoundVerifierEnvironment;
        let mut tasks = vec![task("alpha")];
        tasks[0].verifier = Some(BoundVerifierEnvironment::new(
            crate::model::wire::plan::ImageSource::prebuilt("grader:one".into())
                .unwrap()
                .with_bundled_tests(),
            ArtifactDigest::from_bytes(b"original-verifier-context"),
            None,
            None,
            None,
        ));
        let mut prepared = entry(&tasks[0]);
        let mut manifest = PreparedRegistryImages {
            schema: PREPARED_REGISTRY_IMAGES_SCHEMA.into(),
            entries: vec![prepared.clone()],
        };
        assert!(attach_registry_images(&mut tasks, &manifest).is_err());
        let (image, bytes, config) = metadata_from_config(
            br#"{"os":"linux","architecture":"amd64","config":{"WorkingDir":"/grader"}}"#.to_vec(),
        );
        prepared.verifier = Some(PreparedRegistryVerifierEntry {
            source_digest: tasks[0].verifier.as_ref().unwrap().source_digest.clone(),
            workdir: "/grader".into(),
            uv_is_proven: false,
            image,
            manifest_json: String::from_utf8(bytes).unwrap(),
            config_json: String::from_utf8(config).unwrap(),
        });
        manifest.entries = vec![prepared];
        attach_registry_images(&mut tasks, &manifest).unwrap();
        crate::execution::task::image::workdir::resolve(&mut tasks[0], None).unwrap();
        assert_eq!(
            tasks[0].verifier.as_ref().unwrap().workdir.as_deref(),
            Some("/grader")
        );
        assert!(
            tasks[0]
                .verifier_image_reference()
                .unwrap()
                .contains("@sha256:")
        );
    }
}
