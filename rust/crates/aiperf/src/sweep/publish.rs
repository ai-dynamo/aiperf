// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep aggregate publication shared by the local profile host and the
//! Kubernetes sweep controller: the static sweep aggregate with its SLA policy,
//! the QMC sampling design, the controller bundle and `search_history.json`,
//! all written through the descriptor-pinned artifact boundary.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use aiperf_core::config::model::phase::SlaFilter;
use aiperf_core::model::report::aggregate_output::FailedTrial;
use aiperf_core::model::report::aggregate_output::SweepAggregate;
use aiperf_core::model::report::aggregate_output::SweepCellAggregate;
use aiperf_results::export::aggregate_confidence::{render_confidence_csv, render_confidence_json};
use aiperf_results::export::aggregate_sweep::{render_sweep_csv, sweep_json_value};
use aiperf_workloads::resolve::config::sampling::{SamplingDesign, parse_sweep_sla_filters};
use aiperf_workloads::resolve::config::sweep::ParameterSweepMode;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::sweep::artifacts::PinnedArtifactRoot;
use crate::sweep::pareto::resolve_pareto_axes;
use crate::sweep::recipe::{recipe_filter_json, recipe_row_breaches};
use crate::sweep::trials::{ProfileRunOutcome, ProfileRunResult};

pub fn failed_trial_records(results: &[ProfileRunResult]) -> Vec<FailedTrial> {
    results
        .iter()
        .filter_map(|result| match &result.outcome {
            ProfileRunOutcome::Succeeded(_) => None,
            ProfileRunOutcome::Failed { error } | ProfileRunOutcome::Cancelled { error } => {
                Some(FailedTrial {
                    label: result.label.clone(),
                    error: error.clone(),
                })
            }
        })
        .collect()
}

pub fn sweep_has_successful_cell(cells: &[SweepCellAggregate]) -> bool {
    cells.iter().any(|cell| cell.num_successful_runs > 0)
}

pub fn static_sweep_relative(has_multiple_trials: bool, sweep_mode: ParameterSweepMode) -> PathBuf {
    match (has_multiple_trials, sweep_mode) {
        (true, ParameterSweepMode::Repeated) => PathBuf::from("aggregate/sweep_aggregate"),
        _ => PathBuf::from("sweep_aggregate"),
    }
}

/// The per-cell aggregate directory for one static coordinate.
///
/// The repeated multi-trial layout groups every cell under `aggregate/`; every
/// other layout puts the aggregate inside the coordinate's own directory. One
/// definition, because the publication and the rotation that clears a prior
/// generation must name the same directory.
pub fn static_cell_aggregate_relative(
    dir_name: &str,
    has_multiple_trials: bool,
    sweep_mode: ParameterSweepMode,
) -> PathBuf {
    match (has_multiple_trials, sweep_mode) {
        (true, ParameterSweepMode::Repeated) => PathBuf::from("aggregate").join(dir_name),
        _ => PathBuf::from(dir_name).join("aggregate"),
    }
}

/// Every aggregate directory one static invocation may publish write-once.
///
/// These are planned publication paths: rotation precedes trials, so a failed
/// or cancelled invocation may never republish them. Prior results stay in
/// history, not necessarily at their canonical paths. A prior sweep with
/// coordinates absent from this plan keeps those directories in place.
pub fn static_aggregate_directories(
    coordinate_dir_names: &[String],
    has_multiple_trials: bool,
    sweep_mode: ParameterSweepMode,
    sampling_design_published: bool,
    is_sweep: bool,
) -> Vec<PathBuf> {
    let mut directories = Vec::new();
    if is_sweep {
        directories.extend(coordinate_dir_names.iter().map(|dir_name| {
            static_cell_aggregate_relative(dir_name, has_multiple_trials, sweep_mode)
        }));
        directories.push(static_sweep_relative(has_multiple_trials, sweep_mode));
    } else if has_multiple_trials {
        // A non-sweep multi-run publishes its collated aggregate at
        // `<root>/aggregate` and refuses an existing directory there.
        directories.push(PathBuf::from(
            aiperf_results::export::aggregate_confidence::AGGREGATE_DIRECTORY,
        ));
    }
    if sampling_design_published {
        // The QMC design is published at the top level before any cell runs, and
        // its pair is write-once. A multi-trial repeated sweep publishes its
        // sweep aggregate under `aggregate/`, so this is a distinct directory.
        directories.push(PathBuf::from("sweep_aggregate"));
    }
    directories.sort();
    directories.dedup();
    // Never move an ancestor and its own descendant in one pass: the second
    // move would name a path the first already relocated.
    let mut outermost: Vec<PathBuf> = Vec::with_capacity(directories.len());
    for directory in directories {
        if !outermost.iter().any(|kept| directory.starts_with(kept)) {
            outermost.push(directory);
        }
    }
    outermost
}

/// Rotate the aggregate generation a previous invocation left behind.
///
/// Sweep and collated aggregates are published write-once, so re-running into
/// the artifact directory a previous invocation used would otherwise fail with
/// `File exists` — after every trial had already run. Archiving the prior
/// generation into `.aiperf-history/run-NNNN`, the same rotation the per-run
/// artifacts already use, keeps a re-run working without overwriting or
/// deleting the earlier results.
///
/// Only directories that already exist are moved, so a first run creates no
/// history generation. Whole selected subtrees move, including user-added
/// contents; per-trial report histories remain separate below their own roots.
/// A failed or cancelled rerun may not republish any of these directories.
/// The QMC sampling design is published after this runs, so the directory this
/// invocation pre-publishes is never the one moved.
pub fn rotate_prior_aggregate_generation(
    artifacts: &PinnedArtifactRoot,
    artifact_root: &Path,
    directories: &[PathBuf],
) -> Result<Option<PathBuf>> {
    let mut present = Vec::new();
    for directory in directories {
        if artifacts
            .directory_exists(directory)
            .with_context(|| format!("inspect prior aggregate directory {}", directory.display()))?
        {
            present.push(directory.clone());
        }
    }
    if present.is_empty() {
        return Ok(None);
    }
    let root = std::path::absolute(artifact_root).context("resolve aggregate archive root")?;
    let (archive, relative) = artifacts.create_history_generation()?;
    let destination = root.join(&relative);
    tracing::info!(
        archive = %destination.display(),
        "Archiving prior AIPerf aggregates at the artifact root (per-trial reports use separate histories)"
    );
    for directory in present {
        artifacts
            .archive_directory(&directory, &archive)
            .with_context(|| format!("archive prior aggregate {}", directory.display()))?;
    }
    Ok(Some(relative))
}

pub fn publish_static_cell_confidence(
    artifacts: &PinnedArtifactRoot,
    relative: &Path,
    aggregate: &aiperf_core::model::report::aggregate_output::ConfidenceAggregate,
) -> Result<()> {
    if let Some(parent) = relative.parent()
        && !parent.as_os_str().is_empty()
    {
        artifacts
            .ensure_directory(parent)
            .context("create pinned per-cell aggregate parent")?;
    }
    let json = render_confidence_json(aggregate).context("render per-cell confidence JSON")?;
    let csv = render_confidence_csv(aggregate).context("render per-cell confidence CSV")?;
    artifacts.publish_atomic_pair(
        relative,
        [
            ("profile_export_aiperf_aggregate.json", &json),
            ("profile_export_aiperf_aggregate.csv", &csv),
        ],
    )
}

/// Publish one adaptive confidence pair, accepting only an identical generation
/// an earlier interrupted invocation already committed. Static publication keeps
/// its strict write-once behavior; adaptive recovery needs this bounded,
/// content-verified retry because per-cell pairs precede the sweep pair and the
/// terminal journal record.
pub fn publish_adaptive_cell_confidence(
    artifacts: &PinnedArtifactRoot,
    relative: &Path,
    aggregate: &aiperf_core::model::report::aggregate_output::ConfidenceAggregate,
) -> Result<()> {
    let json = render_confidence_json(aggregate).context("render adaptive confidence JSON")?;
    let csv = render_confidence_csv(aggregate).context("render adaptive confidence CSV")?;
    publish_adaptive_pair(artifacts, relative, json, csv, true)
}

/// Admit an identical adaptive JSON/CSV generation or publish it for the first
/// time. A partial or different destination is never overwritten.
fn publish_adaptive_pair(
    artifacts: &PinnedArtifactRoot,
    relative: &Path,
    json: Vec<u8>,
    csv: Vec<u8>,
    is_confidence: bool,
) -> Result<()> {
    publish_adaptive_pair_with_sync(
        artifacts,
        relative,
        json,
        csv,
        is_confidence,
        |root, path| root.sync_directory(path),
    )
}

fn publish_adaptive_pair_with_sync(
    artifacts: &PinnedArtifactRoot,
    relative: &Path,
    json: Vec<u8>,
    csv: Vec<u8>,
    is_confidence: bool,
    sync_directory: impl FnOnce(&PinnedArtifactRoot, &Path) -> Result<()>,
) -> Result<()> {
    let (json_name, csv_name) = if is_confidence {
        (
            "profile_export_aiperf_aggregate.json",
            "profile_export_aiperf_aggregate.csv",
        )
    } else {
        (
            "profile_export_aiperf_sweep.json",
            "profile_export_aiperf_sweep.csv",
        )
    };
    let json_relative = relative.join(json_name);
    let csv_relative = relative.join(csv_name);
    let read_existing = |path: &Path, expected: &[u8]| -> Result<Option<Vec<u8>>> {
        match artifacts.read_bounded(path, expected.len()) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
            {
                Ok(None)
            }
            Err(error) => Err(error)
                .with_context(|| format!("inspect existing adaptive aggregate {}", path.display())),
        }
    };
    let existing_json = read_existing(&json_relative, &json)?;
    let existing_csv = read_existing(&csv_relative, &csv)?;
    match (existing_json, existing_csv) {
        (Some(existing_json), Some(existing_csv)) => {
            ensure!(
                existing_json == json && existing_csv == csv,
                "adaptive aggregate generation differs at {}",
                relative.display()
            );
            // The earlier publish may have made the pair visible immediately
            // before a parent-directory fsync failed. Re-establish rename
            // durability before a resumed search can journal completion.
            sync_directory(
                artifacts,
                relative.parent().unwrap_or_else(|| Path::new("")),
            )
            .context("sync identical adaptive aggregate generation")?;
            Ok(())
        }
        (None, None) => {
            if let Some(parent) = relative.parent()
                && !parent.as_os_str().is_empty()
            {
                artifacts
                    .ensure_directory(parent)
                    .context("create adaptive aggregate parent")?;
            }
            artifacts.publish_atomic_pair(relative, [(json_name, &json), (csv_name, &csv)])
        }
        _ => bail!(
            "adaptive aggregate generation is incomplete at {}",
            relative.display()
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn publish_static_sweep_aggregate(
    artifact_root: &Path,
    pinned_artifacts: Option<&PinnedArtifactRoot>,
    has_multiple_trials: bool,
    sweep_mode: ParameterSweepMode,
    confidence_level: f64,
    cells: Vec<SweepCellAggregate>,
    sla_filters: &[SlaFilter],
    recipe_name: Option<&str>,
    sampling_design_published: bool,
) -> Result<Option<SweepAggregate>> {
    publish_sweep_aggregate_with_policy(
        artifact_root,
        pinned_artifacts,
        has_multiple_trials,
        sweep_mode,
        confidence_level,
        cells,
        sla_filters,
        recipe_name,
        sampling_design_published,
        false,
    )
}

/// Publish the adaptive sweep pair with content-verified retry semantics for
/// generations committed before an interrupted terminal journal append.
#[allow(clippy::too_many_arguments)]
pub fn publish_adaptive_sweep_aggregate(
    artifact_root: &Path,
    pinned_artifacts: Option<&PinnedArtifactRoot>,
    has_multiple_trials: bool,
    sweep_mode: ParameterSweepMode,
    confidence_level: f64,
    cells: Vec<SweepCellAggregate>,
    sla_filters: &[SlaFilter],
    recipe_name: Option<&str>,
) -> Result<Option<SweepAggregate>> {
    publish_sweep_aggregate_with_policy(
        artifact_root,
        pinned_artifacts,
        has_multiple_trials,
        sweep_mode,
        confidence_level,
        cells,
        sla_filters,
        recipe_name,
        false,
        true,
    )
}

/// Select the adaptive cells visible in the oracle's final artifact generation.
/// Each coordinate keeps its first successful proposal's row position, while its
/// last successful proposal supplies the metrics. A coordinate with no successful
/// proposal keeps its first-seen position and last failed cell. Global attempt
/// and failure totals are restored from the complete input separately, so
/// superseded proposals are not erased.
fn adaptive_publication_cell_indices(cells: &[SweepCellAggregate]) -> Vec<usize> {
    let mut first_by_coordinate = BTreeMap::new();
    let mut first_successful_by_coordinate = BTreeMap::new();
    let mut last_by_coordinate = BTreeMap::new();
    let mut last_successful_by_coordinate = BTreeMap::new();
    for (index, cell) in cells.iter().enumerate() {
        let key = cell
            .parameters
            .iter()
            .map(|(name, value)| (name.clone(), value.to_string()))
            .collect::<BTreeMap<_, _>>();
        first_by_coordinate.entry(key.clone()).or_insert(index);
        last_by_coordinate.insert(key.clone(), index);
        if cell.num_successful_runs > 0 {
            first_successful_by_coordinate
                .entry(key.clone())
                .or_insert(index);
            last_successful_by_coordinate.insert(key, index);
        }
    }
    let mut selected = first_by_coordinate
        .into_iter()
        .map(|(key, first)| {
            let row_position = first_successful_by_coordinate
                .get(&key)
                .copied()
                .unwrap_or(first);
            let index = last_successful_by_coordinate
                .get(&key)
                .copied()
                .or_else(|| last_by_coordinate.get(&key).copied())
                .unwrap_or(first);
            (row_position, index)
        })
        .collect::<Vec<_>>();
    selected.sort_unstable_by_key(|(row_position, _)| *row_position);
    selected.into_iter().map(|(_, index)| index).collect()
}

#[allow(clippy::too_many_arguments)]
fn publish_sweep_aggregate_with_policy(
    artifact_root: &Path,
    pinned_artifacts: Option<&PinnedArtifactRoot>,
    has_multiple_trials: bool,
    sweep_mode: ParameterSweepMode,
    confidence_level: f64,
    cells: Vec<SweepCellAggregate>,
    sla_filters: &[SlaFilter],
    recipe_name: Option<&str>,
    sampling_design_published: bool,
    allow_identical: bool,
) -> Result<Option<SweepAggregate>> {
    // A failed-only matrix has no meaningful sweep report. Its cells remain
    // available to a mixed matrix; here there is deliberately no output
    // generation to avoid a misleading failure-only aggregate directory.
    if !sweep_has_successful_cell(&cells) {
        return Ok(None);
    }
    let sweep_relative = static_sweep_relative(has_multiple_trials, sweep_mode);
    if pinned_artifacts.is_none() {
        std::fs::create_dir_all(artifact_root).context("create sweep aggregate artifact root")?;
    }
    let sweep_mode_name = match sweep_mode {
        ParameterSweepMode::Repeated => "repeated",
        ParameterSweepMode::Independent => "independent",
    };
    let adaptive_totals = if allow_identical {
        Some(
            SweepAggregate::from_cells(sweep_mode_name, confidence_level, cells.clone())
                .map_err(|error| anyhow::anyhow!(error))
                .context("build adaptive all-proposal sweep totals")?,
        )
    } else {
        None
    };
    let cells = if allow_identical {
        adaptive_publication_cell_indices(&cells)
            .into_iter()
            .map(|index| cells[index].clone())
            .collect()
    } else {
        cells
    };
    let mut sweep = SweepAggregate::from_cells(sweep_mode_name, confidence_level, cells)
        .map_err(|error| anyhow::anyhow!(error))
        .context("build typed static sweep aggregate")?;
    if let Some(totals) = adaptive_totals {
        sweep.num_runs = totals.num_runs;
        sweep.num_successful_runs = totals.num_successful_runs;
        sweep.failed_runs = totals.failed_runs;
        sweep.metadata.num_trials_per_value = totals.metadata.num_trials_per_value;
        sweep.metadata.sweep_parameters = totals.metadata.sweep_parameters;
    }
    let constraints = apply_static_sweep_sla_policy(&mut sweep, sla_filters)?;
    let owned_artifacts = pinned_artifacts
        .is_none()
        .then(|| PinnedArtifactRoot::open(artifact_root))
        .transpose()?;
    let artifacts = pinned_artifacts
        .or(owned_artifacts.as_ref())
        .context("static sweep artifact root was not pinned")?;
    if let Some(parent) = sweep_relative.parent()
        && !parent.as_os_str().is_empty()
    {
        artifacts
            .ensure_directory(parent)
            .context("create pinned static sweep aggregate parent")?;
    }
    let json = render_static_sweep_json(&sweep, constraints.as_ref(), recipe_name)
        .context("render policy-aware static sweep JSON")?;
    let csv = render_sweep_csv(&sweep).context("render typed static sweep CSV")?;
    if sampling_design_published && sweep_relative == Path::new("sweep_aggregate") {
        // QMC creates this directory before any cell launches. Keep both
        // aggregate files individually atomic without replacing the immutable
        // design and provenance already published beside them.
        artifacts
            .ensure_directory(&sweep_relative)
            .context("open pre-published QMC sweep aggregate directory")?;
        artifacts
            .publish_new_atomic(
                &sweep_relative.join("profile_export_aiperf_sweep.json"),
                &json,
            )
            .context("publish pinned static sweep JSON beside QMC design")?;
        artifacts
            .publish_new_atomic(
                &sweep_relative.join("profile_export_aiperf_sweep.csv"),
                &csv,
            )
            .context("publish pinned static sweep CSV beside QMC design")?;
    } else if allow_identical {
        publish_adaptive_pair(artifacts, &sweep_relative, json, csv, false)
            .context("publish or verify adaptive sweep aggregate pair")?;
    } else {
        artifacts
            .publish_atomic_pair(
                &sweep_relative,
                [
                    ("profile_export_aiperf_sweep.json", &json),
                    ("profile_export_aiperf_sweep.csv", &csv),
                ],
            )
            .context("publish pinned static sweep aggregate pair")?;
    }
    Ok(Some(sweep))
}

pub fn publish_sampling_design(
    artifacts: &PinnedArtifactRoot,
    design: &SamplingDesign,
) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(design).context("encode QMC sampling design")?;
    let provenance = serde_json::to_vec_pretty(&design.provenance)
        .context("encode QMC sampling design provenance")?;
    artifacts.ensure_directory(Path::new("sweep_aggregate"))?;
    artifacts
        .publish_new_atomic(
            Path::new("sweep_aggregate/sampling_design_provenance.json"),
            &provenance,
        )
        .context("publish QMC sampling design provenance before benchmark launch")?;
    artifacts
        .publish_new_atomic(Path::new("sweep_aggregate/sampling_design.json"), &bytes)
        .context("publish QMC sampling design before benchmark launch")
}

/// Publish one immutable Kubernetes sweep sampling design through the same
/// descriptor-pinned artifact boundary used by local profile.
///
/// Reconciliation is idempotent only when both existing files match exactly.
/// Partial, mismatched, oversized, or symlinked state fails closed.
pub fn publish_kube_sweep_sampling_design(
    root: &Path,
    relative_dir: &Path,
    design: &[u8],
    provenance: &[u8],
) -> Result<()> {
    ensure!(
        !design.is_empty() && !provenance.is_empty(),
        "Kubernetes sampling design artifacts must not be empty"
    );
    let artifacts = PinnedArtifactRoot::open(root).context("open Kubernetes result root")?;
    let pair_dir = relative_dir.join("sweep_aggregate");
    let design_path = pair_dir.join("sampling_design.json");
    let provenance_path = pair_dir.join("sampling_design_provenance.json");
    let read_existing = |path: &Path, expected: &[u8]| -> Result<Option<Vec<u8>>> {
        match artifacts.read_bounded(path, expected.len()) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
            {
                Ok(None)
            }
            Err(error) => Err(error).with_context(|| {
                format!(
                    "inspect existing Kubernetes sampling design artifact {}",
                    path.display()
                )
            }),
        }
    };
    let existing_design = read_existing(&design_path, design)?;
    let existing_provenance = read_existing(&provenance_path, provenance)?;
    match (existing_design, existing_provenance) {
        (Some(existing_design), Some(existing_provenance)) => {
            ensure!(
                existing_design == design && existing_provenance == provenance,
                "existing Kubernetes sampling design artifacts do not match this materialization"
            );
            Ok(())
        }
        (None, None) => {
            artifacts
                .ensure_directory(relative_dir)
                .context("create Kubernetes sweep result parent")?;
            artifacts
                .publish_atomic_pair(
                    &pair_dir,
                    [
                        ("sampling_design.json", design),
                        ("sampling_design_provenance.json", provenance),
                    ],
                )
                .context("publish Kubernetes sampling design artifact pair")
        }
        _ => bail!("Kubernetes sampling design artifact pair is incomplete"),
    }
}

/// Read a controller artifact through the descriptor-pinned, bounded boundary.
pub fn read_kube_sweep_artifact(root: &Path, relative: &Path) -> Result<Option<Vec<u8>>> {
    let artifacts = PinnedArtifactRoot::open(root)?;
    match artifacts.read_bounded(relative, 64 * 1024 * 1024) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// Return the terminal outcome sealed in the canonical sweep parent.
fn kube_sweep_bundle_terminal_phase(files: &BTreeMap<PathBuf, Vec<u8>>) -> Result<String> {
    let mut parents = files.iter().filter(|(path, _)| {
        path.file_name().and_then(|name| name.to_str()) == Some("aggregate.json")
    });
    let (path, bytes) = parents
        .next()
        .context("Kubernetes sweep bundle lacks aggregate.json")?;
    ensure!(
        parents.next().is_none(),
        "Kubernetes sweep bundle contains multiple aggregate.json files"
    );
    let parent: Value = serde_json::from_slice(bytes)
        .with_context(|| format!("decode Kubernetes sweep parent {}", path.display()))?;
    let phase = parent
        .get("phase")
        .and_then(Value::as_str)
        .with_context(|| format!("Kubernetes sweep parent {} lacks a phase", path.display()))?;
    ensure!(
        matches!(
            phase,
            "Succeeded" | "PartiallyFailed" | "Failed" | "Cancelled"
        ),
        "Kubernetes sweep parent phase is not terminal"
    );
    Ok(phase.to_owned())
}

/// Commit the canonical controller bundle before exposing it to the sidecar.
/// No child caches or other top-level paths are published onto the shared PVC.
pub fn publish_kube_sweep_bundle(root: &Path, files: &BTreeMap<PathBuf, Vec<u8>>) -> Result<()> {
    let artifacts = PinnedArtifactRoot::open(root)?;
    ensure!(
        read_kube_sweep_artifact(
            root,
            Path::new(aiperf_results::results_layout::READY_MARKER_NAME)
        )?
        .is_none(),
        "refuse to modify a ready sweep bundle"
    );
    let terminal_phase = kube_sweep_bundle_terminal_phase(files)?;
    for (relative, bytes) in files {
        if let Some(parent) = relative.parent() {
            artifacts.ensure_directory(parent)?;
        }
        artifacts.publish_replace_atomic(relative, bytes)?;
    }
    // Match the results-root marker's key order and outcome attestation. The
    // bundle is complete even when its settled sweep phase is not a success.
    let mut marker = serde_json::Map::new();
    marker.insert("ready".to_owned(), Value::Bool(true));
    marker.insert(
        "was_cancelled".to_owned(),
        Value::Bool(terminal_phase == "Cancelled"),
    );
    marker.insert("partial".to_owned(), Value::Bool(false));
    marker.insert("terminal_phase".to_owned(), Value::String(terminal_phase));
    let marker = serde_json::to_vec(&marker).context("encode Kubernetes sweep ready marker")?;
    artifacts.publish_new_atomic(
        Path::new(aiperf_results::results_layout::READY_MARKER_NAME),
        &marker,
    )
}

/// Publish an adaptive search's `search_history.json` into `relative_dir`
/// beneath `root`, atomically REPLACING any previous generation — the writer
/// rewrites the trajectory after every iteration, mirroring the oracle
/// orchestrator's incremental `write_search_history` cadence. `relative_dir`
/// is the epoch archive directory on the Kubernetes path and empty for the
/// local profile path, whose artifact lands at the artifact root itself.
/// Returns whether the bytes changed; an identical payload is left in place so
/// a reconcile that observed no new terminal trial does not churn the shared
/// results volume.
pub fn publish_search_history(
    root: &Path,
    relative_dir: &Path,
    payload: &serde_json::Value,
) -> Result<bool> {
    let bytes = serde_json::to_vec_pretty(payload).context("encode adaptive search history")?;
    let artifacts = PinnedArtifactRoot::open(root).context("open adaptive result root")?;
    let path = relative_dir.join("search_history.json");
    match artifacts.open_file(&path) {
        Ok(file) => {
            let length = file
                .metadata()
                .with_context(|| format!("stat existing search history {}", path.display()))?
                .len();
            // A different-length generation cannot be identical. Do not read it:
            // a fixed comparison cap would let one successful large write block
            // every later update. The stable bounded read covers the only case
            // where byte equality is possible, using the payload already in
            // memory as the limit rather than imposing an artifact size limit.
            if length == bytes.len() as u64 {
                let existing =
                    aiperf_core::fsio::artifact_file::read_open_file_bounded(file, length)
                        .with_context(|| {
                            format!("inspect existing search history {}", path.display())
                        })?;
                if existing == bytes {
                    return Ok(false);
                }
            }
        }
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) => {}
        Err(error) => {
            return Err(error)
                .with_context(|| format!("inspect existing search history {}", path.display()));
        }
    }
    // An empty `relative_dir` names the artifact root, which is already open.
    if !relative_dir.as_os_str().is_empty() {
        artifacts
            .ensure_directory(relative_dir)
            .context("create adaptive search history parent")?;
    }
    artifacts
        .publish_replace_atomic(&path, &bytes)
        .context("publish adaptive search history")?;
    Ok(true)
}

struct StaticSweepSlaSummary {
    active_filters: Vec<Value>,
    feasible_count: usize,
    infeasible_count: usize,
}

fn apply_static_sweep_sla_policy(
    sweep: &mut SweepAggregate,
    filters: &[SlaFilter],
) -> Result<Option<StaticSweepSlaSummary>> {
    if filters.is_empty() {
        return Ok(None);
    }
    let successful_indices = sweep
        .per_combination_metrics
        .iter()
        .enumerate()
        .filter_map(|(index, cell)| (!cell.metrics.is_empty()).then_some(index))
        .collect::<Vec<_>>();
    let mut feasible_indices = Vec::new();
    for &index in &successful_indices {
        if recipe_row_breaches(sweep, index, filters)?.is_empty() {
            feasible_indices.push(index);
        }
    }
    if feasible_indices.is_empty() {
        // Match the canonical analyzer: best configurations fall back to the
        // full successful set, while an infeasible Pareto frontier is empty.
        sweep.pareto_optimal.clear();
    } else {
        // The subset analysis is derived from the rows this aggregate already
        // holds: rebuilding a second aggregate from a copy of the cells
        // duplicated the whole cell set (metrics maps and confidence
        // aggregates) for a result that depends only on the rows.
        let (best_configurations, pareto_optimal) = sweep.analysis_over_rows(&feasible_indices);
        sweep.best_configurations = best_configurations;
        sweep.pareto_optimal = pareto_optimal;
    }
    Ok(Some(StaticSweepSlaSummary {
        active_filters: filters.iter().map(recipe_filter_json).collect(),
        feasible_count: feasible_indices.len(),
        infeasible_count: successful_indices.len() - feasible_indices.len(),
    }))
}

/// Render Kubernetes strategy mirrors with the local sweep's SLA analysis.
pub fn render_kube_sweep_reports(
    mode: &str,
    confidence_level: f64,
    mut cells: Vec<SweepCellAggregate>,
    spec: &Value,
) -> Result<(Vec<u8>, Vec<u8>)> {
    // Display labels may coincide after credential redaction. Aggregation
    // identity is the coordinate index, never its public display string.
    let labels = cells
        .iter_mut()
        .enumerate()
        .map(|(index, cell)| {
            let public = std::mem::replace(&mut cell.label, format!("variation_{index}"));
            (cell.label.clone(), public)
        })
        .collect::<BTreeMap<_, _>>();
    let mut sweep = SweepAggregate::from_cells(mode, confidence_level, cells.clone())
        .map_err(|error| anyhow::anyhow!(error))?;
    let filters = spec
        .get("slaFilters")
        .or_else(|| spec.get("sla_filters"))
        .filter(|value| !value.is_null())
        .map(|authored| parse_sweep_sla_filters(authored, "sweep"))
        .transpose()?
        .unwrap_or_default();
    let constraints = apply_static_sweep_sla_policy(&mut sweep, &filters)?;
    for failed in &mut sweep.failed_runs {
        if let Some((label, trial)) = failed.label.split_once(':')
            && let Some(public) = labels.get(label)
        {
            failed.label = format!("{public}:{trial}");
        }
    }
    let recipe_name = spec
        .get("recipeName")
        .or_else(|| spec.get("recipe_name"))
        .and_then(Value::as_str);
    Ok((
        render_static_sweep_json(&sweep, constraints.as_ref(), recipe_name)?,
        render_sweep_csv(&sweep)?,
    ))
}

fn render_static_sweep_json(
    sweep: &SweepAggregate,
    constraints: Option<&StaticSweepSlaSummary>,
    recipe_name: Option<&str>,
) -> Result<Vec<u8>> {
    // The document is built once as a tree and encoded once: decoding
    // `render_sweep_json`'s bytes back into a `Value` only to re-encode
    // them added a full serialize/parse pass per sweep report.
    let mut document: Value = sweep_json_value(sweep);
    let metadata = document
        .get_mut("metadata")
        .and_then(Value::as_object_mut)
        .context("typed static sweep JSON metadata must be an object")?;
    if let Some(constraints) = constraints {
        metadata.insert(
            "sla_constraints".to_owned(),
            serde_json::json!({
                "active_filters": constraints.active_filters,
                "feasible_count": constraints.feasible_count,
                "infeasible_count": constraints.infeasible_count,
            }),
        );
    }
    // The oracle stamps the active recipe's declared axes onto every sweep
    // aggregate (`_sweep_aggregate.py`: `metadata.pareto_axes =
    // axes.model_dump()`), not just the Kubernetes report mirror. This is
    // artifact-contract parity: the stamp is written so the published JSON
    // names the axes the recipe declared. Absent for an unknown or axis-less
    // recipe, matching the oracle's `if axes is not None` guard.
    if let Some(axes) = resolve_pareto_axes(recipe_name) {
        metadata.insert("pareto_axes".to_owned(), axes.to_json());
    }
    serde_json::to_vec_pretty(&document).context("encode policy-aware static sweep JSON")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kube_bundle_ready_marker_attests_the_sealed_terminal_phase() {
        for (phase, was_cancelled) in [
            ("Succeeded", false),
            ("PartiallyFailed", false),
            ("Failed", false),
            ("Cancelled", true),
        ] {
            let root = tempfile::tempdir().expect("create Kubernetes sweep result root");
            let files = BTreeMap::from([(
                PathBuf::from("bench/sweeps/example/1778027130/aggregate.json"),
                serde_json::to_vec(&serde_json::json!({"phase": phase}))
                    .expect("encode sweep parent"),
            )]);
            publish_kube_sweep_bundle(root.path(), &files)
                .expect("publish terminal Kubernetes sweep bundle");
            let marker: Value = serde_json::from_slice(
                &std::fs::read(
                    root.path()
                        .join(aiperf_results::results_layout::READY_MARKER_NAME),
                )
                .expect("read Kubernetes sweep ready marker"),
            )
            .expect("decode Kubernetes sweep ready marker");
            assert_eq!(
                marker,
                serde_json::json!({
                    "ready": true,
                    "was_cancelled": was_cancelled,
                    "partial": false,
                    "terminal_phase": phase,
                }),
                "{phase}"
            );
        }
    }

    #[test]
    fn kube_bundle_rejects_invalid_terminal_parents_before_writing() {
        let parent_path = "bench/sweeps/example/1778027130/aggregate.json";
        let files = |bytes: &[u8]| BTreeMap::from([(PathBuf::from(parent_path), bytes.to_vec())]);
        let mut multiple = files(br#"{"phase":"Succeeded"}"#);
        multiple.insert(
            PathBuf::from("other/aggregate.json"),
            br#"{"phase":"Failed"}"#.to_vec(),
        );
        for (files, expected_error) in [
            (BTreeMap::new(), "lacks aggregate.json"),
            (multiple, "multiple aggregate.json"),
            (files(b"not json"), "decode Kubernetes sweep parent"),
            (files(br#"{"totalVariations":1}"#), "lacks a phase"),
            (files(br#"{"phase":"Running"}"#), "phase is not terminal"),
        ] {
            let root = tempfile::tempdir().expect("create Kubernetes sweep result root");
            let error = publish_kube_sweep_bundle(root.path(), &files)
                .expect_err("invalid terminal parent must not publish");
            assert!(
                format!("{error:#}").contains(expected_error),
                "expected {expected_error:?}, got {error:#}"
            );
            assert_eq!(
                std::fs::read_dir(root.path())
                    .expect("read untouched result root")
                    .count(),
                0,
                "invalid terminal parent wrote artifacts for {expected_error}"
            );
        }
    }

    #[test]
    fn kube_bundle_ready_refusal_precedes_terminal_parent_validation() {
        let root = tempfile::tempdir().expect("create Kubernetes sweep result root");
        let ready = root
            .path()
            .join(aiperf_results::results_layout::READY_MARKER_NAME);
        let original = br#"{"ready":true,"terminal_phase":"Succeeded"}"#;
        std::fs::write(&ready, original).expect("plant existing ready marker");

        let error = publish_kube_sweep_bundle(root.path(), &BTreeMap::new())
            .expect_err("ready bundle must refuse modification before payload validation");
        assert!(
            format!("{error:#}").contains("refuse to modify a ready sweep bundle"),
            "{error:#}"
        );
        assert_eq!(
            std::fs::read(ready).expect("read preserved marker"),
            original
        );
    }

    #[test]
    fn failed_static_coordinate_remains_in_the_typed_sweep_input() {
        let trials = vec![
            ProfileRunResult::failed(
                0,
                "run_0001",
                PathBuf::from("failed/one"),
                Some("connection refused".to_owned()),
            ),
            ProfileRunResult::cancelled(
                1,
                "run_0002",
                PathBuf::from("failed/two"),
                Some("cancelled".to_owned()),
            ),
        ];
        let cell = SweepCellAggregate::failed(
            "unavailable-model",
            vec![("variables.model".to_owned(), Value::from("org/unavailable"))],
            failed_trial_records(&trials),
        );
        let sweep = SweepAggregate::from_cells("independent", 0.95, vec![cell])
            .expect("all-failed coordinate is valid sweep input");

        assert_eq!(sweep.num_runs, 2);
        assert_eq!(sweep.num_successful_runs, 0);
        assert_eq!(sweep.failed_runs.len(), 2);
        assert_eq!(sweep.failed_runs[0].label, "unavailable-model:run_0001");
        assert_eq!(sweep.per_combination_metrics.len(), 1);
        assert!(sweep.per_combination_metrics[0].metrics.is_empty());
    }

    #[test]
    fn all_failed_static_sweep_does_not_admit_report_publication() {
        let artifacts = tempfile::tempdir().expect("create artifact root");
        let failed = SweepCellAggregate::failed(
            "offline",
            vec![("variables.model".to_owned(), Value::from("offline"))],
            vec![FailedTrial {
                label: "run_0001".to_owned(),
                error: Some("connection refused".to_owned()),
            }],
        );
        assert!(!sweep_has_successful_cell(std::slice::from_ref(&failed)));
        publish_static_sweep_aggregate(
            artifacts.path(),
            None,
            false,
            ParameterSweepMode::Independent,
            0.95,
            vec![failed],
            &[],
            None,
            false,
        )
        .expect("all-failed sweep suppresses publication");
        assert!(
            !artifacts.path().join("sweep_aggregate").exists(),
            "all-failed sweeps must not publish a report directory"
        );

        let successful = SweepCellAggregate::from_confidence(
            "available",
            vec![("variables.model".to_owned(), Value::from("available"))],
            aiperf_core::model::report::aggregate_output::ConfidenceAggregate {
                dataset_provenance: None,

                submission: None,

                num_runs: 1,
                num_successful_runs: 1,
                failed_runs: Vec::new(),
                confidence_level: 0.95,
                run_labels: vec!["run_0001".to_owned()],
                single_run: true,
                cooldown_seconds: 0.0,
                metrics: BTreeMap::new(),
            },
        );
        assert!(sweep_has_successful_cell(&[successful]));
    }

    fn successful_cell(label: &str) -> SweepCellAggregate {
        SweepCellAggregate::from_confidence(
            label,
            vec![("phases.profiling.concurrency".to_owned(), Value::from(8))],
            aiperf_core::model::report::aggregate_output::ConfidenceAggregate {
                dataset_provenance: None,
                submission: None,
                num_runs: 1,
                num_successful_runs: 1,
                failed_runs: Vec::new(),
                confidence_level: 0.95,
                run_labels: vec!["run_0001".to_owned()],
                single_run: true,
                cooldown_seconds: 0.0,
                metrics: BTreeMap::new(),
            },
        )
    }

    #[test]
    fn adaptive_repeated_coordinate_uses_last_success_and_preserves_all_totals() {
        let failed = SweepCellAggregate::failed(
            "search_iter_0002",
            vec![("phases.profiling.concurrency".to_owned(), Value::from(8))],
            vec![FailedTrial {
                label: "run_0001".to_owned(),
                error: Some("injected failure".to_owned()),
            }],
        );
        let cells = vec![
            successful_cell("search_iter_0000"),
            successful_cell("search_iter_0001"),
            failed,
        ];
        assert_eq!(adaptive_publication_cell_indices(&cells), vec![1]);

        let artifacts = tempfile::tempdir().expect("create artifact root");
        let sweep = publish_adaptive_sweep_aggregate(
            artifacts.path(),
            None,
            false,
            ParameterSweepMode::Repeated,
            0.95,
            cells,
            &[],
            None,
        )
        .expect("publish repeated adaptive coordinate")
        .expect("successful adaptive cells publish a sweep");
        assert_eq!(sweep.num_runs, 3);
        assert_eq!(sweep.num_successful_runs, 2);
        assert_eq!(sweep.failed_runs.len(), 1);
        assert_eq!(sweep.failed_runs[0].label, "search_iter_0002:run_0001");
        assert_eq!(sweep.metadata.num_trials_per_value, 1);
        assert_eq!(sweep.per_combination_metrics.len(), 1);
    }

    #[test]
    fn adaptive_rows_follow_the_first_successful_proposal_order() {
        let failed = SweepCellAggregate::failed(
            "search_iter_0000",
            vec![("phases.profiling.concurrency".to_owned(), Value::from(8))],
            vec![FailedTrial {
                label: "run_0001".to_owned(),
                error: Some("injected failure".to_owned()),
            }],
        );
        let mut other = successful_cell("search_iter_0001");
        other.parameters = vec![("phases.profiling.concurrency".to_owned(), Value::from(9))];
        let cells = vec![failed, other, successful_cell("search_iter_0002")];
        assert_eq!(adaptive_publication_cell_indices(&cells), vec![1, 2]);
    }

    #[test]
    fn identical_adaptive_retry_reestablishes_confidence_directory_durability() {
        let artifacts = tempfile::tempdir().expect("create artifact root");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("open pinned root");
        let aggregate = aiperf_core::model::report::aggregate_output::ConfidenceAggregate {
            dataset_provenance: None,
            submission: None,
            num_runs: 1,
            num_successful_runs: 1,
            failed_runs: Vec::new(),
            confidence_level: 0.95,
            run_labels: vec!["run_0001".to_owned()],
            single_run: true,
            cooldown_seconds: 0.0,
            metrics: BTreeMap::new(),
        };
        let relative = Path::new("aggregate/concurrency_3");
        publish_adaptive_cell_confidence(&pinned, relative, &aggregate)
            .expect("publish the initial confidence generation");

        let json = render_confidence_json(&aggregate).expect("render expected JSON");
        let csv = render_confidence_csv(&aggregate).expect("render expected CSV");
        let error = publish_adaptive_pair_with_sync(
            &pinned,
            relative,
            json.clone(),
            csv.clone(),
            true,
            |_, path| {
                assert_eq!(path, Path::new("aggregate"));
                bail!("injected identical-recovery directory sync failure")
            },
        )
        .expect_err("directory sync failure must not admit terminal completion");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("sync identical adaptive aggregate generation"),
            "{rendered}"
        );
        assert!(
            rendered.contains("injected identical-recovery directory sync failure"),
            "{rendered}"
        );
        assert!(
            artifacts
                .path()
                .join(relative)
                .join("profile_export_aiperf_aggregate.json")
                .is_file()
        );
        publish_adaptive_pair_with_sync(&pinned, relative, json, csv, true, |root, path| {
            root.sync_directory(path)
        })
        .expect("ordinary identical recovery re-establishes directory durability");
    }

    fn published_metadata(recipe_name: Option<&str>) -> Value {
        let artifacts = tempfile::tempdir().expect("create artifact root");
        publish_static_sweep_aggregate(
            artifacts.path(),
            None,
            false,
            ParameterSweepMode::Independent,
            0.95,
            vec![successful_cell("concurrency-8")],
            &[],
            recipe_name,
            false,
        )
        .expect("publish local sweep aggregate")
        .expect("successful sweep publishes an aggregate");
        let bytes = std::fs::read(
            artifacts
                .path()
                .join("sweep_aggregate/profile_export_aiperf_sweep.json"),
        )
        .expect("read published sweep JSON");
        let document: Value = serde_json::from_slice(&bytes).expect("decode sweep JSON");
        document
            .get("metadata")
            .cloned()
            .expect("sweep JSON carries metadata")
    }

    #[test]
    fn local_static_sweep_stamps_recipe_pareto_axes() {
        // Oracle `_sweep_aggregate.py` stamps `metadata.pareto_axes` from the
        // active recipe on the LOCAL aggregate, not only on the Kubernetes
        // report mirror.
        let metadata = published_metadata(Some("concurrency-ramp"));
        assert_eq!(
            metadata["pareto_axes"],
            serde_json::json!({
                "x_metric": "request_latency",
                "x_stat": "p95",
                "x_minimize": true,
                "y_metric": "output_token_throughput",
                "y_stat": "avg",
                "y_maximize": true,
                "series_keys": [],
            })
        );
    }

    #[test]
    fn local_static_sweep_stamps_series_keys_for_pareto_sweep() {
        let metadata = published_metadata(Some("pareto-sweep"));
        assert_eq!(
            metadata["pareto_axes"]["series_keys"],
            serde_json::json!(["isl", "osl"])
        );
        assert_eq!(metadata["pareto_axes"]["x_stat"], "p95");
    }

    #[test]
    fn local_static_sweep_omits_pareto_axes_without_a_recipe() {
        for recipe in [None, Some("not-a-registered-recipe")] {
            let metadata = published_metadata(recipe);
            assert!(
                metadata.get("pareto_axes").is_none(),
                "recipe {recipe:?} declares no axes, so the stamp must be absent"
            );
        }
    }

    #[test]
    fn repeated_multirun_sweep_uses_nested_aggregate_directory() {
        assert_eq!(
            static_sweep_relative(true, ParameterSweepMode::Repeated),
            PathBuf::from("aggregate/sweep_aggregate")
        );
        assert_eq!(
            static_sweep_relative(false, ParameterSweepMode::Repeated),
            PathBuf::from("sweep_aggregate")
        );
        assert_eq!(
            static_sweep_relative(true, ParameterSweepMode::Independent),
            PathBuf::from("sweep_aggregate")
        );
    }

    #[test]
    fn search_history_replaces_same_length_different_content() {
        let root = tempfile::tempdir().expect("create adaptive result root");
        let relative = Path::new("ns/sweeps/example/epoch");
        let first = serde_json::json!({"iterations": [1]});
        let second = serde_json::json!({"iterations": [2]});
        let expected = serde_json::to_vec_pretty(&second).expect("encode expected search history");
        assert_eq!(
            serde_json::to_vec_pretty(&first).unwrap().len(),
            expected.len()
        );

        assert!(publish_search_history(root.path(), relative, &first).unwrap());
        assert!(publish_search_history(root.path(), relative, &second).unwrap());
        assert_eq!(
            std::fs::read(root.path().join(relative).join("search_history.json"))
                .expect("read replacement search history"),
            expected
        );
    }

    #[test]
    fn search_history_replaces_oversized_generation_with_valid_update() {
        let root = tempfile::tempdir().expect("create adaptive result root");
        let relative = Path::new("ns/sweeps/example/epoch");
        let oversized = serde_json::json!({
            "iterations": [{"variation_values": {"prompt": "x".repeat(4 * 1024 * 1024)}}]
        });
        let valid = serde_json::json!({"iterations": [], "convergence_reason": "max_iterations"});
        let path = root.path().join(relative).join("search_history.json");

        assert!(
            publish_search_history(root.path(), relative, &oversized)
                .expect("publish an oversized valid trajectory")
        );
        assert!(std::fs::metadata(&path).unwrap().len() > 4 * 1024 * 1024);
        assert!(
            !publish_search_history(root.path(), relative, &oversized)
                .expect("identical oversized reconciliation remains idempotent")
        );
        assert!(
            publish_search_history(root.path(), relative, &valid)
                .expect("replace the oversized generation with a valid update")
        );
        assert_eq!(
            std::fs::read(&path).expect("read the replacement search history"),
            serde_json::to_vec_pretty(&valid).expect("encode expected search history")
        );
        assert!(
            !publish_search_history(root.path(), relative, &valid)
                .expect("identical valid reconciliation remains idempotent")
        );
    }

    #[test]
    fn kube_sampling_design_publication_is_atomic_exact_and_idempotent() {
        let artifacts = tempfile::tempdir().expect("create Kubernetes result root");
        let relative = Path::new("ns/sweeps/example/epoch");
        let design = br#"{"type":"sobol"}"#;
        let provenance = br#"{"digest":"blake3:test"}"#;

        publish_kube_sweep_sampling_design(artifacts.path(), relative, design, provenance)
            .expect("publish Kubernetes sampling design");
        publish_kube_sweep_sampling_design(artifacts.path(), relative, design, provenance)
            .expect("accept exact reconciliation");

        let published = artifacts.path().join(relative).join("sweep_aggregate");
        assert_eq!(
            std::fs::read(published.join("sampling_design.json")).unwrap(),
            design
        );
        assert_eq!(
            std::fs::read(published.join("sampling_design_provenance.json")).unwrap(),
            provenance
        );
        let error = publish_kube_sweep_sampling_design(
            artifacts.path(),
            relative,
            br#"{"type":"latin_hypercube"}"#,
            provenance,
        )
        .expect_err("mismatched reconciliation must fail closed");
        assert!(error.to_string().contains("do not match"), "{error:#}");

        let partial = tempfile::tempdir().expect("create partial Kubernetes result root");
        let partial_dir = partial.path().join(relative).join("sweep_aggregate");
        std::fs::create_dir_all(&partial_dir).unwrap();
        std::fs::write(partial_dir.join("sampling_design.json"), design).unwrap();
        let error =
            publish_kube_sweep_sampling_design(partial.path(), relative, design, provenance)
                .expect_err("partial artifact pair must fail closed");
        assert!(error.to_string().contains("incomplete"), "{error:#}");
    }

    #[cfg(unix)]
    #[test]
    fn kube_sampling_design_publication_rejects_symlinked_pair_directory() {
        use std::os::unix::fs::symlink;

        let artifacts = tempfile::tempdir().expect("create Kubernetes result root");
        let outside = tempfile::tempdir().expect("create outside directory");
        let relative = Path::new("ns/sweeps/example/epoch");
        let parent = artifacts.path().join(relative);
        std::fs::create_dir_all(&parent).unwrap();
        symlink(outside.path(), parent.join("sweep_aggregate")).unwrap();

        let error = publish_kube_sweep_sampling_design(
            artifacts.path(),
            relative,
            br#"{"type":"sobol"}"#,
            br#"{"digest":"blake3:test"}"#,
        )
        .expect_err("symlinked artifact pair directory must fail closed");
        assert!(
            format!("{error:#}").contains("descriptor-relative"),
            "{error:#}"
        );
        assert!(std::fs::read_dir(outside.path()).unwrap().next().is_none());
    }

    #[test]
    fn aggregate_rotation_names_every_write_once_directory() {
        let single_trial_sweep = static_aggregate_directories(
            &["concurrency_1".to_owned(), "concurrency_2".to_owned()],
            false,
            ParameterSweepMode::Independent,
            false,
            true,
        );
        assert_eq!(
            single_trial_sweep,
            vec![
                PathBuf::from("concurrency_1/aggregate"),
                PathBuf::from("concurrency_2/aggregate"),
                PathBuf::from("sweep_aggregate"),
            ]
        );

        let repeated_sweep = static_aggregate_directories(
            &["concurrency_1".to_owned()],
            true,
            ParameterSweepMode::Repeated,
            false,
            true,
        );
        assert_eq!(
            repeated_sweep,
            vec![
                PathBuf::from("aggregate/concurrency_1"),
                PathBuf::from("aggregate/sweep_aggregate"),
            ]
        );

        // The QMC design is published at the top level even in the repeated
        // layout, so it is a third, distinct directory.
        let qmc_repeated_sweep = static_aggregate_directories(
            &["concurrency_1".to_owned()],
            true,
            ParameterSweepMode::Repeated,
            true,
            true,
        );
        assert_eq!(
            qmc_repeated_sweep,
            vec![
                PathBuf::from("aggregate/concurrency_1"),
                PathBuf::from("aggregate/sweep_aggregate"),
                PathBuf::from("sweep_aggregate"),
            ]
        );

        let multi_run =
            static_aggregate_directories(&[], true, ParameterSweepMode::Independent, false, false);
        assert_eq!(multi_run, vec![PathBuf::from("aggregate")]);

        // A single run publishes no aggregate, so it has nothing to rotate.
        assert!(
            static_aggregate_directories(&[], false, ParameterSweepMode::Independent, false, false)
                .is_empty()
        );
    }

    #[test]
    fn rotation_archives_the_prior_generation_and_leaves_a_first_run_untouched() {
        let root = tempfile::tempdir().expect("create artifact root");
        let artifacts = PinnedArtifactRoot::open(root.path()).expect("pin artifact root");
        let directories = vec![
            PathBuf::from("concurrency_1/aggregate"),
            PathBuf::from("sweep_aggregate"),
        ];

        // Nothing has been published yet, so a first invocation creates no
        // history generation at all.
        assert_eq!(
            rotate_prior_aggregate_generation(&artifacts, root.path(), &directories)
                .expect("rotate an empty artifact root"),
            None
        );
        assert!(!root.path().join(".aiperf-history").exists());

        std::fs::create_dir_all(root.path().join("concurrency_1/aggregate")).unwrap();
        std::fs::write(
            root.path()
                .join("concurrency_1/aggregate/profile_export_aiperf_aggregate.json"),
            b"{}",
        )
        .unwrap();
        std::fs::create_dir_all(root.path().join("sweep_aggregate")).unwrap();
        std::fs::write(
            root.path()
                .join("sweep_aggregate/profile_export_aiperf_sweep.json"),
            b"{}",
        )
        .unwrap();
        // A directory this invocation will not publish is left in place.
        std::fs::create_dir_all(root.path().join("concurrency_3/aggregate")).unwrap();

        assert_eq!(
            rotate_prior_aggregate_generation(&artifacts, root.path(), &directories)
                .expect("rotate the prior generation"),
            Some(PathBuf::from(".aiperf-history/run-0001"))
        );
        let archive = root.path().join(".aiperf-history/run-0001");
        assert!(
            archive
                .join("concurrency_1/aggregate/profile_export_aiperf_aggregate.json")
                .is_file()
        );
        assert!(
            archive
                .join("sweep_aggregate/profile_export_aiperf_sweep.json")
                .is_file()
        );
        assert!(!root.path().join("concurrency_1/aggregate").exists());
        assert!(!root.path().join("sweep_aggregate").exists());
        assert!(root.path().join("concurrency_3/aggregate").is_dir());

        // The write-once publication the rotation exists to clear now succeeds.
        publish_static_cell_confidence(
            &artifacts,
            Path::new("concurrency_1/aggregate"),
            &aiperf_core::model::report::aggregate_output::ConfidenceAggregate {
                dataset_provenance: None,
                submission: None,
                num_runs: 1,
                num_successful_runs: 1,
                failed_runs: Vec::new(),
                confidence_level: 0.95,
                run_labels: vec!["run_0001".to_owned()],
                single_run: true,
                cooldown_seconds: 0.0,
                metrics: BTreeMap::new(),
            },
        )
        .expect("republish the per-cell aggregate after rotation");
    }

    /// Repeated-layout siblings share one archive parent. This runs on Windows
    /// as well as Unix and checks the actual moves, not just computed strings.
    #[test]
    fn rotation_repeated_siblings_preserve_whole_subtrees_and_other_cells() {
        let root = tempfile::tempdir().unwrap();
        let artifacts = PinnedArtifactRoot::open(root.path()).unwrap();
        let directories = static_aggregate_directories(
            &["concurrency_1".to_owned(), "concurrency_2".to_owned()],
            true,
            ParameterSweepMode::Repeated,
            false,
            true,
        );
        for directory in &directories {
            artifacts
                .ensure_directory(&directory.join("nested"))
                .unwrap();
            artifacts
                .publish_new_atomic(
                    &directory.join("nested/annotation.txt"),
                    b"keep whole subtree",
                )
                .unwrap();
        }
        artifacts
            .ensure_directory(Path::new("aggregate/concurrency_3"))
            .unwrap();
        let relative = rotate_prior_aggregate_generation(&artifacts, root.path(), &directories)
            .unwrap()
            .expect("archive populated siblings");
        for directory in directories {
            assert_eq!(
                std::fs::read(
                    root.path()
                        .join(&relative)
                        .join(&directory)
                        .join("nested/annotation.txt")
                )
                .unwrap(),
                b"keep whole subtree",
            );
            assert!(!artifacts.directory_exists(&directory).unwrap());
        }
        assert!(
            artifacts
                .directory_exists(Path::new("aggregate/concurrency_3"))
                .unwrap()
        );
    }

    #[test]
    fn rotation_directory_probes_and_archive_collisions_fail_closed() {
        let root = tempfile::tempdir().unwrap();
        let artifacts = PinnedArtifactRoot::open(root.path()).unwrap();
        let relative = Path::new("aggregate/cell");
        assert!(!artifacts.directory_exists(relative).unwrap());
        artifacts.ensure_directory(relative).unwrap();
        artifacts
            .publish_new_atomic(&relative.join("source.txt"), b"source")
            .unwrap();
        assert!(artifacts.directory_exists(relative).unwrap());
        assert!(
            artifacts
                .directory_exists(&relative.join("source.txt"))
                .is_err()
        );
        let (archive, history) = artifacts.create_history_generation().unwrap();
        archive.ensure_directory(relative).unwrap();
        archive
            .publish_new_atomic(&relative.join("destination.txt"), b"destination")
            .unwrap();
        assert!(artifacts.archive_directory(relative, &archive).is_err());
        assert_eq!(
            std::fs::read(root.path().join(relative).join("source.txt")).unwrap(),
            b"source"
        );
        assert_eq!(
            std::fs::read(
                root.path()
                    .join(history)
                    .join(relative)
                    .join("destination.txt")
            )
            .unwrap(),
            b"destination",
        );
    }

    /// A move that fails after the archive-side parents exist must not leave an
    /// empty parent tree inside the reserved generation: an empty `run-NNNN`
    /// reads as an archived run whose artifacts are missing.
    ///
    /// The no-replace rename needs write permission on the source parent, so a
    /// read-only source parent fails the first move after `archive_directory`
    /// created `<generation>/concurrency_1`. Root bypasses that permission
    /// check, so a privileged body hands the tree to an unprivileged uid and
    /// drops to it; `setuid` is process-global, so the body runs in a fresh
    /// process.
    #[cfg(unix)]
    #[test]
    fn rotation_move_failure_leaves_the_reserved_generation_empty() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::rotation_move_failure_leaves_the_reserved_generation_empty"
            ),
            &[],
        ) {
            return;
        }
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        // SAFETY: a plain process attribute read.
        if unsafe { libc::geteuid() } == 0 {
            let name = std::ffi::CString::new(root.path().as_os_str().as_bytes()).unwrap();
            // SAFETY: a NUL-terminated live path and numeric ids.
            assert_eq!(
                unsafe { libc::chown(name.as_ptr(), 65534, 65534) },
                0,
                "chown {}",
                root.path().display()
            );
            // SAFETY: an isolated child process; the group id precedes the user id.
            assert_eq!(unsafe { libc::setgid(65534) }, 0, "setgid");
            assert_eq!(unsafe { libc::setuid(65534) }, 0, "setuid");
        }
        let artifacts = PinnedArtifactRoot::open(root.path()).unwrap();
        let relative = Path::new("concurrency_1/aggregate");
        artifacts.ensure_directory(relative).unwrap();
        artifacts
            .publish_new_atomic(&relative.join("prior.json"), b"prior")
            .unwrap();
        let source_parent = root.path().join("concurrency_1");
        std::fs::set_permissions(&source_parent, std::fs::Permissions::from_mode(0o500)).unwrap();
        let error =
            rotate_prior_aggregate_generation(&artifacts, root.path(), &[relative.to_path_buf()])
                .expect_err("a move that cannot rename its source must fail the rotation");
        std::fs::set_permissions(&source_parent, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(
            format!("{error:#}").contains("archive prior aggregate concurrency_1/aggregate"),
            "{error:#}"
        );
        // The generation keeps its reserved number but holds nothing: the
        // parents the failed move created are gone.
        let generation = root.path().join(".aiperf-history/run-0001");
        assert!(generation.is_dir());
        let leftovers: Vec<_> = std::fs::read_dir(&generation)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert!(leftovers.is_empty(), "failed rotation left {leftovers:?}");
        // The source is untouched, so a retry still has the prior results.
        assert_eq!(
            std::fs::read(root.path().join(relative).join("prior.json")).unwrap(),
            b"prior"
        );
    }

    /// The QMC design is published before any cell runs, so its directory is the
    /// first write-once collision a QMC re-run meets. Rotation runs before the
    /// design is pre-published, so it clears a previous invocation's directory
    /// and never the one this invocation is about to create.
    #[test]
    fn rotation_clears_the_prepublished_design_directory_for_a_rerun() {
        let root = tempfile::tempdir().expect("create artifact root");
        let artifacts = PinnedArtifactRoot::open(root.path()).expect("pin artifact root");
        let design = Path::new("sweep_aggregate/sampling_design.json");
        let provenance = Path::new("sweep_aggregate/sampling_design_provenance.json");
        let directories = vec![PathBuf::from("sweep_aggregate")];

        // A first invocation pre-publishes its design.
        artifacts
            .ensure_directory(Path::new("sweep_aggregate"))
            .unwrap();
        artifacts
            .publish_new_atomic(design, br#"{"type":"sobol"}"#)
            .unwrap();
        artifacts
            .publish_new_atomic(provenance, br#"{"digest":"blake3:first"}"#)
            .unwrap();

        // Rotation happens before the design publish, so it sees the prior
        // invocation's directory and moves it whole.
        assert_eq!(
            rotate_prior_aggregate_generation(&artifacts, root.path(), &directories)
                .expect("rotate the prior design generation"),
            Some(PathBuf::from(".aiperf-history/run-0001"))
        );
        let archive = root.path().join(".aiperf-history/run-0001/sweep_aggregate");
        assert!(archive.join("sampling_design.json").is_file());
        assert!(archive.join("sampling_design_provenance.json").is_file());

        // The re-run's own pre-publication succeeds without colliding.
        artifacts
            .ensure_directory(Path::new("sweep_aggregate"))
            .unwrap();
        artifacts
            .publish_new_atomic(design, br#"{"type":"sobol"}"#)
            .expect("republish the sampling design after rotation");
        let published = std::fs::read(root.path().join(design)).unwrap();
        assert_eq!(published, br#"{"type":"sobol"}"#);
    }

    #[cfg(unix)]
    #[test]
    fn rotation_refuses_a_substituted_aggregate_directory() {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir().expect("create artifact root");
        let outside = tempfile::tempdir().expect("create outside directory");
        let artifacts = PinnedArtifactRoot::open(root.path()).expect("pin artifact root");
        symlink(outside.path(), root.path().join("sweep_aggregate")).unwrap();

        let error = rotate_prior_aggregate_generation(
            &artifacts,
            root.path(),
            &[PathBuf::from("sweep_aggregate")],
        )
        .expect_err("a substituted aggregate directory must fail closed");
        assert!(
            format!("{error:#}").contains("inspect prior aggregate directory sweep_aggregate"),
            "{error:#}"
        );
        assert!(std::fs::read_dir(outside.path()).unwrap().next().is_none());
    }

    /// Capture the production INFO field, not a separately calculated expected
    /// path. Logging a relative generation makes `is_absolute` fail, and
    /// the announced destination must actually contain the preserved subtree.
    /// A sibling test can poison the callsite's interest cache after this
    /// fixture's subscriber is created but before the production INFO executes;
    /// child isolation prevents that registration race.
    #[test]
    fn rotation_notice_announces_the_absolute_archive_destination() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::rotation_notice_announces_the_absolute_archive_destination"
            ),
            &[],
        ) {
            return;
        }
        use std::sync::{Arc, Mutex};

        struct ArchiveNotices(Arc<Mutex<Vec<String>>>);

        impl tracing::field::Visit for ArchiveNotices {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "archive" {
                    self.0.lock().unwrap().push(format!("{value:?}"));
                }
            }
        }

        impl tracing::Subscriber for ArchiveNotices {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                *metadata.level() == tracing::Level::INFO
            }

            fn new_span(&self, _attributes: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }

            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }

            fn event(&self, event: &tracing::Event<'_>) {
                let mut visitor = Self(Arc::clone(&self.0));
                event.record(&mut visitor);
            }

            fn enter(&self, _span: &tracing::span::Id) {}

            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let root =
            tempfile::tempdir().expect("create artifact root away from the working directory");
        let aggregate = root.path().join("aggregate");
        std::fs::create_dir(&aggregate).unwrap();
        std::fs::write(aggregate.join("prior.json"), b"preserved prior aggregate").unwrap();
        let artifacts = PinnedArtifactRoot::open(root.path()).unwrap();
        let notices = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(ArchiveNotices(Arc::clone(&notices)), || {
            rotate_prior_aggregate_generation(
                &artifacts,
                root.path(),
                &[PathBuf::from("aggregate")],
            )
        })
        .expect("rotate through the production notice");

        let notices = notices.lock().unwrap();
        assert_eq!(
            notices.len(),
            1,
            "one archive notice per generation: {notices:?}"
        );
        let destination = Path::new(&notices[0]);
        assert!(
            destination.is_absolute(),
            "archive notice is relative: {destination:?}"
        );
        assert_eq!(
            std::fs::read(destination.join("aggregate/prior.json")).unwrap(),
            b"preserved prior aggregate",
        );
        assert!(!aggregate.exists(), "the announced subtree must have moved");
    }
}
