// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Private artifact data trees, separate from Install and curated public reports.

#[cfg(unix)]
use crate::runs::trial::ArtifactOutcome;
use crate::runs::trial::CollectedArtifact;
use anyhow::Result;
use serde_json::Value;
use std::path::Path;

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
pub(crate) mod tests;
#[cfg(unix)]
pub(crate) mod unix;

/// Persist one trial's private artifact collection and its canonical manifest.
/// Raw link text is data, never host traversal authority. Member inventories
/// describe captured bytes; later archive entries may change hardlink aliases.
pub fn write_declared_artifacts(
    trial_dir: &Path,
    artifacts: &[CollectedArtifact],
) -> Result<Vec<Value>> {
    if artifacts.is_empty() {
        return Ok(Vec::new());
    }
    #[cfg(not(unix))]
    {
        let _ = trial_dir;
        anyhow::bail!("private artifact materialization requires descriptor-relative host support");
    }
    #[cfg(unix)]
    {
        write_declared_tree(
            unix::Tree::create(trial_dir, unix::TreeKind::Declared)?,
            artifacts,
        )
    }
}

/// Writes declared data through held custody; label interprets absolute links, never host IO.
pub fn write_declared_artifacts_at(
    trial_dir: &std::fs::File,
    label: &Path,
    artifacts: &[CollectedArtifact],
) -> Result<Vec<Value>> {
    if artifacts.is_empty() {
        return Ok(Vec::new());
    }
    #[cfg(not(unix))]
    {
        let _ = (trial_dir, label);
        anyhow::bail!("private artifact materialization requires descriptor-relative host support");
    }
    #[cfg(unix)]
    {
        write_declared_tree(
            unix::Tree::create_at(trial_dir, label, unix::TreeKind::Declared)?,
            artifacts,
        )
    }
}

#[cfg(unix)]
fn write_declared_tree(
    mut tree: unix::Tree,
    artifacts: &[CollectedArtifact],
) -> Result<Vec<Value>> {
    let mut entries = Vec::new();
    let has_manifest_provenance = artifacts.iter().all(|artifact| {
        artifact.declaration.service_presence().is_some() && artifact.selected_kind().is_some()
    });
    entries.try_reserve_exact(artifacts.len())?;
    entries.resize(artifacts.len(), Value::Null);
    for main in [true, false] {
        let mut manifest = Vec::new();
        let mut pass_ordinals = Vec::new();
        manifest.try_reserve_exact(artifacts.len())?;
        for (ordinal, artifact) in artifacts
            .iter()
            .enumerate()
            .filter(|(_, artifact)| (artifact.declaration.service() == "main") == main)
        {
            let declaration = &artifact.declaration;
            let destination = artifact.destination();
            let mut entry = crate::runs::trial::artifact::manifest::Entry::captured(artifact).ok();
            let mut entry_value = if let Some(entry) = &entry {
                entry.control_value()?
            } else {
                // Keep captures without recorded provenance inspectable without inventing None/main.
                serde_json::json!({
                    "source": declaration.source(), "status": artifact.outcome.label(),
                    "destination": if destination.is_empty() { "artifacts".into() } else { format!("artifacts/{destination}") },
                    "manifest": "unavailable", "cause": if declaration.service_presence().is_none() { "declaration_provenance_unavailable" } else { "collection_kind_provenance_unavailable" },
                })
            };
            if matches!(artifact.outcome, ArtifactOutcome::Collected { .. }) {
                let result = tree
                    .materialize(artifact, Path::new(&destination))
                    .and_then(|members| {
                        tree.write_inventory(
                            ordinal,
                            &serde_json::json!({
                                "source": declaration.source(), "destination": entry_value["destination"],
                                "service": declaration.service(), "members": members,
                            }),
                        )
                    });
                if result.is_err() {
                    tracing::warn!(
                        "private artifact persistence failed; no successful manifest entry was recorded"
                    );
                    if let Some(entry) = &mut entry {
                        entry.status = crate::runs::trial::artifact::manifest::Status::Failed;
                    }
                    entry_value["status"] = Value::from("failed");
                }
            }
            entries[ordinal] = entry_value;
            pass_ordinals.push(ordinal);
            if let Some(entry) = entry {
                manifest.push(entry);
            }
        }
        if !pass_ordinals.is_empty() && has_manifest_provenance {
            let effect = tree.append_manifest(&manifest)?;
            if matches!(
                effect,
                unix::ManifestEffect::WriteFailed | unix::ManifestEffect::AuthorityBoundary
            ) {
                for ordinal in pass_ordinals {
                    entries[ordinal]["manifest"] = Value::from("unavailable");
                    entries[ordinal]["manifest_cause"] =
                        Value::from(if effect == unix::ManifestEffect::AuthorityBoundary {
                            "host_authority_boundary"
                        } else {
                            "write_failed"
                        });
                }
            }
        }
    }
    tree.finish()?;
    // These annotations belong only to private trial control records.
    // The six-field Harbor manifest above remains unchanged, and curated
    // public report/export consumers never receive private raw inventories.
    for (ordinal, entry) in entries.iter_mut().enumerate() {
        entry["trust"] = Value::from("untrusted");
        if entry["status"] == "ok" {
            entry["inventory"] = Value::from(format!("artifact-inventory/{ordinal:06}.json"));
        }
    }
    Ok(entries)
}

/// Verifier-authored diagnostics have their own private data/control namespace.
/// Authored stdout.txt or manifest.json cannot shadow controller transcripts.
#[cfg(unix)]
fn verifier_manifest(artifact: &CollectedArtifact) -> Value {
    serde_json::json!({
        "source": artifact.declaration.source(),
        "service": artifact.declaration.service(),
        "status": artifact.outcome.label(),
        "trust": "untrusted",
        "path": "verifier-files",
    })
}

#[cfg(unix)]
fn write_verifier_tree(
    mut tree: unix::Tree,
    artifact: &CollectedArtifact,
    mut manifest: Value,
) -> Result<()> {
    let destination = if artifact.is_directory() {
        Path::new("")
    } else {
        Path::new("root")
    };
    match tree
        .materialize(artifact, destination)
        .and_then(|members| tree.write_inventory(0, &serde_json::json!({ "members": members })))
    {
        Ok(()) => {
            manifest["inventory"] = Value::from("verifier-inventory/000000.json");
        }
        Err(_) => {
            manifest["status"] = Value::from("failed");
        }
    }
    tree.finish()?;
    tree.write_verifier_manifest(&manifest)?;
    Ok(())
}

/// Writes verifier-authored diagnostics in their separate private namespace.
pub(crate) fn write_verifier_artifact(
    directory: &Path,
    artifact: &CollectedArtifact,
) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = (directory, artifact);
        anyhow::bail!("private verifier materialization requires descriptor-relative host support");
    }
    #[cfg(unix)]
    {
        let manifest = verifier_manifest(artifact);
        if matches!(artifact.outcome, ArtifactOutcome::Collected { .. }) {
            write_verifier_tree(
                unix::Tree::create(directory, unix::TreeKind::VerifierFiles)?,
                artifact,
                manifest,
            )?;
        } else {
            aiperf_core::fsio::artifact_file::write_create_new(
                &directory.join("verifier-files.json"),
                &serde_json::to_vec(&manifest)?,
            )?;
        }
        Ok(())
    }
}

/// Uses held verifier-output custody and a descriptive absolute link label.
#[cfg(unix)]
pub(crate) fn write_verifier_artifact_at(
    directory: &std::fs::File,
    label: &Path,
    artifact: &CollectedArtifact,
) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = (directory, label, artifact);
        anyhow::bail!("private verifier materialization requires descriptor-relative host support");
    }
    #[cfg(unix)]
    {
        let manifest = verifier_manifest(artifact);
        if matches!(artifact.outcome, ArtifactOutcome::Collected { .. }) {
            write_verifier_tree(
                unix::Tree::create_at(directory, label, unix::TreeKind::VerifierFiles)?,
                artifact,
                manifest,
            )?;
        } else {
            aiperf_core::fsio::artifact_file::write_create_new_at(
                directory,
                "verifier-files.json",
                &serde_json::to_vec(&manifest)?,
            )?;
        }
        Ok(())
    }
}
