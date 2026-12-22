// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retention of lazy publication results before run admission.

use std::path::Path;

use aiperf_eval::execution::task::image::registry::PreparedRegistryImages;
use aiperf_eval::runs::trial::images::publish::{PublishOutcome, write_prepared_images};
use anyhow::Context as _;

/// Retains registry-verified entries and reports any aggregate publication failure.
pub(super) fn finish_image_publication(
    manifest_path: &Path,
    mut manifest: PreparedRegistryImages,
    outcomes: Vec<PublishOutcome>,
    selected_count: usize,
) -> anyhow::Result<()> {
    let retained_count = manifest.entries.len();
    let mut failures = Vec::new();
    for outcome in outcomes {
        match outcome {
            PublishOutcome::Reused(entry) | PublishOutcome::Published(entry) => {
                manifest.entries.push(*entry)
            }
            PublishOutcome::Failed { task, reason } => failures.push(format!("{task}: {reason}")),
        }
    }
    // A later failure must not erase verified progress. The writer validates
    // and atomically replaces the complete manifest before admission fails.
    // With no new entries on failure, leave the previous file (or absence) alone.
    if failures.is_empty() || manifest.entries.len() > retained_count {
        write_prepared_images(manifest_path, &manifest)
            .with_context(|| format!("writing {}", manifest_path.display()))?;
    }
    if !failures.is_empty() {
        anyhow::bail!(
            "publishing the task images this run needs failed for {} of {} task(s): {}",
            failures.len(),
            selected_count,
            failures.join("; ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::digest::artifact_digest::ArtifactDigest;
    use aiperf_eval::execution::task::image::registry::PreparedRegistryImageEntry;
    use aiperf_eval::model::wire::image::{
        ImagePlatform, REGISTRY_IMAGE_SCHEMA, RegistryImageIdentity,
    };
    use aiperf_eval::runs::trial::images::publish::prepared_images;
    use sha2::{Digest as _, Sha256};

    fn entry(task: &str) -> PreparedRegistryImageEntry {
        let config = r#"{"os":"linux","architecture":"amd64"}"#;
        let config_digest = format!("sha256:{:x}", Sha256::digest(config.as_bytes()));
        let manifest_json = serde_json::json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": config_digest,
                "size": config.len()
            },
            "layers": []
        })
        .to_string();
        PreparedRegistryImageEntry {
            task: task.into(),
            source_digest: ArtifactDigest::from_bytes(task.as_bytes()),
            normalized_package_digest: ArtifactDigest::from_bytes(task.as_bytes()),
            authored_step_ordinal: None,
            image: RegistryImageIdentity {
                schema: REGISTRY_IMAGE_SCHEMA.into(),
                repository: "registry.example/team/images".into(),
                manifest_digest: format!("sha256:{:x}", Sha256::digest(manifest_json.as_bytes())),
                config_digest,
                platform: ImagePlatform {
                    os: "linux".into(),
                    architecture: "amd64".into(),
                    variant: None,
                },
            },
            manifest_json,
            config_json: config.into(),
            verifier: None,
        }
    }

    fn failure() -> PublishOutcome {
        PublishOutcome::Failed {
            task: "bad".into(),
            reason: "registry refused".into(),
        }
    }

    #[test]
    fn mixed_publication_persists_verified_progress_before_returning_failure() {
        let directory = tempfile::tempdir().expect("directory");
        let path = directory.path().join("prepared.json");
        let existing = prepared_images(vec![entry("existing")]);
        write_prepared_images(&path, &existing).expect("original manifest");
        let error = finish_image_publication(
            &path,
            existing.clone(),
            vec![
                PublishOutcome::Published(Box::new(entry("published"))),
                failure(),
                PublishOutcome::Reused(Box::new(entry("reused"))),
            ],
            3,
        )
        .expect_err("partial failure must still refuse the run");
        assert!(
            error
                .to_string()
                .contains("failed for 1 of 3 task(s): bad: registry refused")
        );
        let bytes = std::fs::read(&path).expect("retained manifest");
        let retained = PreparedRegistryImages::from_slice(&bytes).expect("valid prepared entries");
        assert_eq!(retained.entries.len(), 3);
        assert_eq!(
            serde_json::to_value(&retained.entries[0]).unwrap(),
            serde_json::to_value(&existing.entries[0]).unwrap()
        );
        assert_eq!(
            retained
                .entries
                .iter()
                .map(|entry| entry.task.as_str())
                .collect::<Vec<_>>(),
            ["existing", "published", "reused"]
        );
        assert!(!retained.entries.iter().any(|entry| entry.task == "bad"));
    }

    #[test]
    fn mixed_first_publication_creates_only_verified_entries() {
        let directory = tempfile::tempdir().expect("directory");
        let path = directory.path().join("prepared.json");
        let error = finish_image_publication(
            &path,
            prepared_images(Vec::new()),
            vec![
                failure(),
                PublishOutcome::Published(Box::new(entry("published"))),
            ],
            2,
        )
        .expect_err("the failed task must still refuse admission");
        assert!(error.to_string().contains("failed for 1 of 2 task(s)"));
        let retained = PreparedRegistryImages::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(retained.entries.len(), 1);
        assert_eq!(retained.entries[0].task, "published");
    }

    #[test]
    fn invalid_progress_cannot_replace_the_existing_manifest() {
        let directory = tempfile::tempdir().expect("directory");
        let path = directory.path().join("prepared.json");
        let existing = prepared_images(vec![entry("existing")]);
        write_prepared_images(&path, &existing).expect("original manifest");
        let before = std::fs::read(&path).expect("original bytes");
        let mut invalid = entry("invalid");
        invalid.config_json = "{}".into();
        let error = finish_image_publication(
            &path,
            existing,
            vec![PublishOutcome::Published(Box::new(invalid)), failure()],
            2,
        )
        .expect_err("invalid entries cannot be retained");
        assert!(error.to_string().contains("writing"));
        assert_eq!(std::fs::read(&path).expect("retained bytes"), before);
    }

    #[test]
    fn all_failed_publication_leaves_existing_manifest_unchanged() {
        let directory = tempfile::tempdir().expect("directory");
        let path = directory.path().join("prepared.json");
        let existing = prepared_images(vec![entry("existing")]);
        write_prepared_images(&path, &existing).expect("original manifest");
        let before = std::fs::read(&path).expect("original bytes");
        assert!(finish_image_publication(&path, existing, vec![failure()], 1).is_err());
        assert_eq!(std::fs::read(&path).expect("retained bytes"), before);
    }

    #[test]
    fn all_failed_publication_does_not_create_an_empty_manifest() {
        let directory = tempfile::tempdir().expect("directory");
        let path = directory.path().join("prepared.json");
        assert!(
            finish_image_publication(&path, prepared_images(Vec::new()), vec![failure()], 1)
                .is_err()
        );
        assert!(!path.exists());
    }

    #[test]
    fn ordinary_first_publication_writes_a_readable_manifest() {
        let directory = tempfile::tempdir().expect("directory");
        let path = directory.path().join("prepared.json");
        finish_image_publication(
            &path,
            prepared_images(Vec::new()),
            vec![PublishOutcome::Published(Box::new(entry("published")))],
            1,
        )
        .expect("successful publication");
        let retained = PreparedRegistryImages::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(retained.entries.len(), 1);
        assert_eq!(retained.entries[0].task, "published");
    }
}
