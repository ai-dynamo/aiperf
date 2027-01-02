// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed structural selection for accepted external replay-suite envelopes.

use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value};

use super::RecordedAgentInputError;
use super::schema::ReplayTaskIdentity;

/// One externally selected task after its source envelope has been discarded.
#[derive(Clone, Debug)]
pub(super) struct SelectedSuiteTask {
    pub(super) identity: ReplayTaskIdentity,
    /// Root-relative recording path selected by the audited dialect rule.
    pub(super) recording: PathBuf,
}

/// Private result of closed structural suite selection.
#[derive(Clone, Debug)]
pub(super) struct SelectedSuiteManifest {
    pub(super) tasks: Vec<SelectedSuiteTask>,
}

/// Detect an accepted external replay suite and select its recordings.
///
/// The selector is structural: filenames and source names carry no authority.
/// A returned recording path has not yet been opened; discovery retains sole
/// ownership of root-contained no-follow acquisition and byte limits.
pub(super) fn detect_and_select_suite_manifest(
    bytes: &[u8],
    manifest_path: &Path,
    replay_root: &Path,
) -> Result<Option<SelectedSuiteManifest>, RecordedAgentInputError> {
    let value: Value = match serde_json::from_slice(bytes) {
        Ok(value) => value,
        Err(_) => return Ok(None),
    };
    // An arbitrary event stream remains a recording even when it lacks a
    // format marker or carries suite-looking source metadata.
    if is_recording_event_stream(&value) {
        return Ok(None);
    }
    let Some(manifest) = value.as_object() else {
        return Ok(None);
    };
    let Some(dialect) = detect_suite_dialect(manifest) else {
        return Ok(None);
    };
    let manifest_path = suite_manifest_path_beneath_root(replay_root, manifest_path)?;
    reject_path_base_overrides(manifest)?;

    let tasks = manifest
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            RecordedAgentInputError(format!(
                "{}: suite manifest has no tasks array",
                manifest_path.display()
            ))
        })?;
    let mut selected = Vec::with_capacity(tasks.len());
    for (ordinal, value) in tasks.iter().enumerate() {
        let task = value.as_object().ok_or_else(|| {
            RecordedAgentInputError(format!(
                "{}: suite task {ordinal} must be an object",
                manifest_path.display()
            ))
        })?;
        reject_path_base_overrides(task)?;
        selected.push(select_task(task, &manifest_path, ordinal, dialect)?);
    }
    Ok(Some(SelectedSuiteManifest { tasks: selected }))
}

/// Normalize a selected source manifest's logical path for dialects whose
/// recording paths are relative to the manifest directory.
///
/// This runs only after the external signature matches, so strict native
/// manifests never acquire a suite path constraint merely from being parsed.
fn suite_manifest_path_beneath_root(
    replay_root: &Path,
    manifest_path: &Path,
) -> Result<PathBuf, RecordedAgentInputError> {
    let relative = if manifest_path.is_absolute() {
        manifest_path.strip_prefix(replay_root).map_err(|_| {
            RecordedAgentInputError(format!(
                "{}: suite manifest escapes replay_root {}",
                manifest_path.display(),
                replay_root.display()
            ))
        })?
    } else {
        manifest_path
    };
    let mut normalized = PathBuf::new();
    for component in relative.components() {
        match component {
            Component::Normal(name) => normalized.push(name),
            Component::CurDir => {}
            _ => {
                return Err(RecordedAgentInputError(format!(
                    "{}: suite manifest path has an invalid component",
                    manifest_path.display()
                )));
            }
        }
    }
    Ok(normalized)
}

/// Whether a generic JSON value is a recorded event stream.
fn is_recording_event_stream(value: &Value) -> bool {
    value
        .as_object()
        .and_then(|object| object.get("events"))
        .is_some_and(Value::is_array)
}

#[derive(Clone, Copy)]
enum SuiteDialect {
    Executable,
    RequestOnly,
}

fn detect_suite_dialect(manifest: &Map<String, Value>) -> Option<SuiteDialect> {
    let has_tasks = manifest
        .get("tasks")
        .and_then(Value::as_array)
        .is_some_and(|tasks| !tasks.is_empty());
    let executable = manifest.get("mode").and_then(Value::as_str) == Some("replay")
        && manifest
            .get("recordings_root")
            .and_then(Value::as_str)
            .is_some_and(|value| !value.trim().is_empty())
        && manifest.get("defaults").is_some_and(Value::is_object)
        && has_tasks;
    if executable {
        return Some(SuiteDialect::Executable);
    }

    // Synthetic and mini-agentic-predictor sources are request replay
    // envelopes. Their complete defaults shape prevents generic task arrays
    // from being reclassified as suites.
    let request_only = !manifest.contains_key("mode")
        && !manifest.contains_key("recordings_root")
        && manifest
            .get("defaults")
            .is_some_and(is_request_only_defaults)
        && has_tasks
        && manifest
            .get("tasks")
            .and_then(Value::as_array)
            .is_some_and(|tasks| {
                tasks.iter().all(|task| {
                    task.as_object().is_some_and(|task| {
                        optional_string(task, "instance_id").is_some()
                            && optional_string(task, "recording").is_some()
                    })
                })
            });
    request_only.then_some(SuiteDialect::RequestOnly)
}

/// Closed discriminator for source-only synthetic/predictor defaults.
///
/// These values authenticate the source shape only. They never become
/// AIPerf replay configuration.
fn is_request_only_defaults(defaults: &Value) -> bool {
    let Some(defaults) = defaults.as_object() else {
        return false;
    };
    let timeout = defaults
        .get("per_inference_timeout")
        .and_then(Value::as_f64)
        .is_some_and(|value| value.is_finite() && value > 0.0);
    let concurrency = defaults
        .get("concurrency")
        .and_then(Value::as_u64)
        .is_some_and(|value| value > 0);
    let warmup = defaults.get("warmup").is_some_and(Value::is_boolean);
    let extra_request_body = defaults
        .get("extra_request_body")
        .is_some_and(Value::is_object);
    let cache_isolation = defaults
        .get("cross_run_cache_isolation")
        .is_some_and(Value::is_boolean);
    let live_response_policy = defaults
        .get("use_live_responses_in_later_prompts")
        .is_some_and(Value::is_boolean);
    let max_tokens = token_targets(defaults.get("max_output_tokens_per_call"));
    let normalization_targets = token_targets(defaults.get("normalization_target_tokens_per_call"));

    timeout
        && concurrency
        && warmup
        && extra_request_body
        && cache_isolation
        && live_response_policy
        && max_tokens
            .zip(normalization_targets)
            .is_some_and(|(max_tokens, normalization_targets)| max_tokens == normalization_targets)
}

fn token_targets(value: Option<&Value>) -> Option<usize> {
    let values = value?.as_array()?;
    (!values.is_empty() && values.iter().all(|value| value.as_u64().is_some()))
        .then_some(values.len())
}

fn reject_path_base_overrides(object: &Map<String, Value>) -> Result<(), RecordedAgentInputError> {
    for field in [
        "recording_path_base",
        "recording_base",
        "recording_root",
        "recordings_path_base",
        "path_base",
    ] {
        if object.contains_key(field) {
            return Err(RecordedAgentInputError(format!(
                "suite manifest field {field:?} would change recording selection"
            )));
        }
    }
    Ok(())
}

fn select_task(
    task: &Map<String, Value>,
    manifest_path: &Path,
    ordinal: usize,
    dialect: SuiteDialect,
) -> Result<SelectedSuiteTask, RecordedAgentInputError> {
    let recording = required_string(task, "recording", manifest_path, ordinal)?;
    if matches!(dialect, SuiteDialect::RequestOnly) {
        return selected_task(
            "synthetic",
            "synthetic",
            required_string(task, "instance_id", manifest_path, ordinal)?,
            None,
            recording,
            PathBase::ManifestDirectory,
            manifest_path,
        );
    }

    if task.contains_key("adapter") {
        let adapter = required_string(task, "adapter", manifest_path, ordinal)?;
        let family = required_string(task, "family", manifest_path, ordinal)?;
        let task_id = required_string(task, "task_id", manifest_path, ordinal)?;
        let primary_role = optional_primary_role(task, manifest_path, ordinal)?;
        return match adapter {
            "pinchbench" | "swebench" => selected_task(
                adapter,
                family,
                task_id,
                primary_role,
                recording,
                PathBase::ReplayRoot,
                manifest_path,
            ),
            "record" => {
                required_string(task, "task_file", manifest_path, ordinal)?;
                if family != "securitycam" {
                    return Err(RecordedAgentInputError(format!(
                        "{}: suite task {ordinal} record adapter requires securitycam family",
                        manifest_path.display()
                    )));
                }
                selected_task(
                    "securitycam",
                    "securitycam",
                    task_id,
                    primary_role,
                    recording,
                    PathBase::ReplayRoot,
                    manifest_path,
                )
            }
            _ => Err(RecordedAgentInputError(format!(
                "{}: suite task {ordinal} has unsupported adapter {adapter:?}",
                manifest_path.display()
            ))),
        };
    }

    if let Some(instance_id) = optional_string(task, "instance_id") {
        return selected_task(
            "swebench",
            "swebench",
            instance_id,
            None,
            recording,
            PathBase::ManifestDirectory,
            manifest_path,
        );
    }
    if let Some(task_id) = optional_string(task, "task_id")
        && task.get("capabilities").is_some_and(Value::is_array)
    {
        return selected_task(
            "pinchbench",
            "pinchbench",
            task_id,
            None,
            recording,
            PathBase::ManifestDirectory,
            manifest_path,
        );
    }
    if let Some(task_id) = optional_string(task, "id")
        && optional_string(task, "task_file").is_some()
    {
        return selected_task(
            "creative_comfyui",
            "creative_comfyui",
            task_id,
            None,
            recording,
            PathBase::ManifestDirectory,
            manifest_path,
        );
    }

    Err(RecordedAgentInputError(format!(
        "{}: suite task {ordinal} does not match an accepted replay-task structure",
        manifest_path.display()
    )))
}

#[derive(Clone, Copy)]
enum PathBase {
    ReplayRoot,
    ManifestDirectory,
}

#[allow(clippy::too_many_arguments)]
fn selected_task(
    adapter: &str,
    family: &str,
    task_id: &str,
    primary_role: Option<&str>,
    recording: &str,
    path_base: PathBase,
    manifest_path: &Path,
) -> Result<SelectedSuiteTask, RecordedAgentInputError> {
    let recording_path = Path::new(recording);
    if recording_path.is_absolute()
        || recording_path.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(RecordedAgentInputError(format!(
            "{}: recording {recording:?} escapes replay_root",
            manifest_path.display()
        )));
    }
    let recording = match path_base {
        PathBase::ReplayRoot => recording_path.to_owned(),
        PathBase::ManifestDirectory => manifest_path
            .parent()
            .unwrap_or_else(|| Path::new(""))
            .join(recording_path),
    };
    Ok(SelectedSuiteTask {
        identity: ReplayTaskIdentity {
            adapter: adapter.to_owned(),
            family: family.to_owned(),
            task_id: task_id.to_owned(),
            primary_role: primary_role.map(ToOwned::to_owned),
        },
        recording,
    })
}

fn required_string<'a>(
    task: &'a Map<String, Value>,
    field: &str,
    manifest_path: &Path,
    ordinal: usize,
) -> Result<&'a str, RecordedAgentInputError> {
    optional_string(task, field).ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: suite task {ordinal} requires non-empty string {field:?}",
            manifest_path.display()
        ))
    })
}

fn optional_primary_role<'a>(
    task: &'a Map<String, Value>,
    manifest_path: &Path,
    ordinal: usize,
) -> Result<Option<&'a str>, RecordedAgentInputError> {
    match task.get("primary_role") {
        None => Ok(None),
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(Some(value)),
        Some(_) => Err(RecordedAgentInputError(format!(
            "{}: suite task {ordinal} primary_role must be a non-empty string when present",
            manifest_path.display()
        ))),
    }
}

fn optional_string<'a>(task: &'a Map<String, Value>, field: &str) -> Option<&'a str> {
    task.get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
}
