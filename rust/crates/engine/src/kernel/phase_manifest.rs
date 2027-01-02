// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Multi-phase workflow manifest emission.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use aiperf_core::protocol::protocol_dto::{PhaseRoleSpec, PhaseSpec};

#[derive(Serialize)]
struct PhaseManifest {
    schema_version: u32,
    phases: Vec<PhaseManifestEntry>,
}

#[derive(Serialize)]
struct AdaptiveScaleManifest {
    schema_version: u32,
    adaptive_phases: Vec<AdaptiveScaleManifestEntry>,
}

#[derive(Serialize)]
struct AdaptiveScaleManifestEntry {
    phase_name: String,
    phase_kind: String,
    phase_index: usize,
    profiling_index: usize,
    events_path: String,
    summary_path: String,
}

/// Pre-run manifest entry for a non-canonical workflow (Rust-only, replaced
/// by the post-run manifest once the run completes).
#[derive(Serialize)]
struct PhaseManifestEntry {
    phase_name: String,
    phase_kind: String,
    phase_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    profiling_index: Option<usize>,
    exclude_from_results: bool,
}

/// Write `phase_manifest.json` when the workflow is not the canonical two-phase shape.
pub fn write_phase_manifest(
    artifact_dir: &Path,
    phases: &[PhaseSpec],
    authored_phase_indices: &[Option<usize>],
) -> Result<()> {
    ensure!(
        phases.len() == authored_phase_indices.len(),
        "phase origin map length differs from execution phases"
    );
    let authored: Vec<_> = phases
        .iter()
        .zip(authored_phase_indices)
        .filter_map(|(phase, index)| index.map(|index| (index, phase)))
        .collect();
    let non_canonical = authored.len() > 2
        || authored
            .iter()
            .any(|(_, phase)| !matches!(phase.common().name.as_str(), "warmup" | "profiling"));
    if !non_canonical {
        return Ok(());
    }
    let mut profiling_index = 0usize;
    let entries = authored
        .into_iter()
        .map(|(phase_index, phase)| {
            let common = phase.common();
            let role = common.semantic_role();
            let profiling_idx = if role == PhaseRoleSpec::Profiling {
                let idx = profiling_index;
                profiling_index += 1;
                Some(idx)
            } else {
                None
            };
            PhaseManifestEntry {
                phase_name: common.name.clone(),
                phase_kind: match role {
                    PhaseRoleSpec::Warmup => "warmup".into(),
                    PhaseRoleSpec::Profiling => "profiling".into(),
                },
                phase_index,
                profiling_index: profiling_idx,
                exclude_from_results: common.exclude_from_results,
            }
        })
        .collect();
    let payload = PhaseManifest {
        schema_version: 1,
        phases: entries,
    };
    let path = artifact_dir.join("phase_manifest.json");
    write_json(&path, &payload)
}

/// Write `adaptive_scale_manifest.json` for runs containing adaptive profiling phases.
pub fn write_adaptive_scale_manifest(
    artifact_dir: &Path,
    phases: &[PhaseSpec],
    authored_phase_indices: &[Option<usize>],
) -> Result<()> {
    ensure!(
        phases.len() == authored_phase_indices.len(),
        "phase origin map length differs from execution phases"
    );
    let mut profiling_index = 0usize;
    let mut entries = Vec::new();
    for (phase, authored_phase_index) in phases.iter().zip(authored_phase_indices) {
        let Some(phase_index) = *authored_phase_index else {
            continue;
        };
        let common = phase.common();
        let role = common.semantic_role();
        let current_profiling_index = if role == PhaseRoleSpec::Profiling {
            let index = profiling_index;
            profiling_index += 1;
            Some(index)
        } else {
            None
        };
        if common.adaptive_scale.is_none() {
            continue;
        }
        let profiling_index = current_profiling_index.with_context(|| {
            format!("adaptive phase {:?} must be a profiling phase", common.name)
        })?;
        let phase_dir = aiperf_core::model::metrics::phase_export_dir(artifact_dir, &common.name)?;
        let phase_rel = phase_dir
            .strip_prefix(artifact_dir)
            .unwrap_or(phase_dir.as_path())
            .to_string_lossy()
            .replace('\\', "/");
        entries.push(AdaptiveScaleManifestEntry {
            phase_name: common.name.clone(),
            phase_kind: match role {
                PhaseRoleSpec::Warmup => "warmup".into(),
                PhaseRoleSpec::Profiling => "profiling".into(),
            },
            phase_index,
            profiling_index,
            events_path: format!("{phase_rel}/adaptive_scale_events.jsonl"),
            summary_path: format!("{phase_rel}/adaptive_scale_summary.json"),
        });
    }
    if entries.is_empty() {
        return Ok(());
    }
    write_adaptive_json(
        &artifact_dir.join("adaptive_scale_manifest.json"),
        &AdaptiveScaleManifest {
            schema_version: 2,
            adaptive_phases: entries,
        },
    )
}

fn write_adaptive_json(path: &Path, payload: &AdaptiveScaleManifest) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating manifest directory {}", parent.display()))?;
    }
    let bytes =
        serde_json::to_vec_pretty(payload).context("serializing adaptive scale manifest")?;
    std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

fn write_json(path: &Path, payload: &PhaseManifest) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating manifest directory {}", parent.display()))?;
    }
    let bytes = serde_json::to_vec_pretty(payload).context("serializing phase manifest")?;
    std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prerun_manifest_omits_synthetic_and_keeps_original_authored_indices() {
        let directory = tempfile::tempdir().unwrap();
        let phase = |name: &str, warmup: bool| -> PhaseSpec {
            serde_json::from_value(serde_json::json!({
                "type": "concurrency", "name": name,
                "exclude_from_results": warmup, "concurrency": 1,
            }))
            .unwrap()
        };
        let phases = vec![
            phase("synthetic", true),
            phase("first", false),
            phase("second", false),
        ];
        write_phase_manifest(directory.path(), &phases, &[None, Some(1), Some(2)]).unwrap();
        let value: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join("phase_manifest.json")).unwrap(),
        )
        .unwrap();
        let entries = value["phases"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["phase_index"], 1);
        assert_eq!(entries[0]["profiling_index"], 0);
        assert_eq!(entries[1]["phase_index"], 2);
        assert_eq!(entries[1]["profiling_index"], 1);
        assert!(write_phase_manifest(directory.path(), &phases, &[Some(0)]).is_err());
    }
}
