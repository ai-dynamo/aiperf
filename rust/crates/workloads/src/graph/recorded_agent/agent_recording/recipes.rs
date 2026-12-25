// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure recorded-agent environment recipe selection.

use crate::graph::tools::{
    CommandTimeoutOverride, ContainerLifecycleBounds, EnvironmentRecipe, ResolvedTraceEnvironment,
    ToolExecutionBackend, TraceEnvironmentError, WorkspaceSpec,
};
use aiperf_core::model::graph::driver::ReplayTaskIdentity;

use super::schema::RecordedAgentMetadata;

/// PinchBench per-command deadline used when `dataset.graph.command_timeout_seconds`
/// is absent. Pinch task commands are short shell steps, so the recipe keeps a
/// tight default rather than inheriting a generous configured bound.
pub const DEFAULT_PINCHBENCH_COMMAND_TIMEOUT_NS: u64 = 30_000_000_000;
/// SWE-Bench per-command deadline used when `dataset.graph.command_timeout_seconds`
/// is absent. Repository test commands run longer than Pinch steps.
pub const DEFAULT_SWEBENCH_COMMAND_TIMEOUT_NS: u64 = 60_000_000_000;

/// Configuration a recipe resolves against, beyond the task identity and the
/// recording's own metadata.
///
/// These travel together because every field comes from the same
/// `dataset.graph` block and is read by every recipe arm. Grouping them keeps
/// call sites self-describing instead of a run of bare positional scalars.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecordedEnvironmentRequest<'a> {
    /// Image for PinchBench tasks. Empty selects local execution outside the
    /// locked standard scenario.
    pub pinch_image: &'a str,
    /// Fallback image for a SWE-Bench task whose recording names none. Ignored
    /// inside the locked standard scenario.
    pub tool_image: Option<&'a str>,
    /// The locked standard scenario refuses local execution and unresolved
    /// images rather than silently degrading the environment.
    pub is_scenario: bool,
    /// User-configured container stop and session-close deadlines. The resolved
    /// recipe transports them to the worker that opens the sandbox.
    pub lifecycle: ContainerLifecycleBounds,
    /// Optional configured per-command deadline, transported the same way. When
    /// it is absent each arm keeps its own default.
    pub command_timeout: CommandTimeoutOverride,
    /// Explicit opt-in to executing recorded tool commands on the host without
    /// a Docker sandbox. Recorded commands are untrusted input; without the
    /// opt-in the local backend is refused, never silently selected.
    pub allow_host_tools: bool,
}

/// Resolve the stock PinchBench or SWE-Bench environment before placement.
pub fn resolve_recorded_environment(
    task: &ReplayTaskIdentity,
    metadata: &RecordedAgentMetadata,
    request: RecordedEnvironmentRequest<'_>,
) -> Result<ResolvedTraceEnvironment, TraceEnvironmentError> {
    let RecordedEnvironmentRequest {
        pinch_image,
        tool_image,
        is_scenario,
        lifecycle,
        command_timeout,
        allow_host_tools,
    } = request;
    let refuse_host_tools = |family: &str| {
        TraceEnvironmentError::new(format!(
            "{family} records no sandbox image: recorded tool commands would execute on the \
             host, which requires the explicit allow_host_tools opt-in (dataset.graph) or a \
             pinned sandbox image"
        ))
    };
    match task.adapter.as_str() {
        "pinchbench" => {
            if pinch_image.trim().is_empty() {
                if is_scenario {
                    return Err(TraceEnvironmentError::new(
                        "PinchBench environment requires a configured image",
                    ));
                }
                if !allow_host_tools {
                    return Err(refuse_host_tools("PinchBench"));
                }
                return Ok(ResolvedTraceEnvironment {
                    kind: EnvironmentRecipe::PinchBench,
                    backend: ToolExecutionBackend::Local,
                    image: String::new(),
                    platform: None,
                    workspace: WorkspaceSpec {
                        files: Vec::new(),
                        workdir: "/workspace".into(),
                        // The local backend runs task commands through a
                        // non-login shell, matching the upstream OpenLAB local
                        // environment (`subprocess.run(command, shell=True)`).
                        // A login shell would source the host's profile and
                        // prepend its output to the merged command wire,
                        // defeating the first-line submission-marker rule and
                        // misreporting completed tasks as exhausted.
                        interpreter: vec!["bash".into(), "-c".into()],
                        mount_workspace: true,
                        command_timeout_ns: command_timeout
                            .resolve(DEFAULT_PINCHBENCH_COMMAND_TIMEOUT_NS),
                    },
                    lifecycle,
                    user: None,
                    environment: std::collections::BTreeMap::new(),
                    resources: None,
                    network: crate::graph::tools::RestoredNetwork::Disabled,
                });
            }
            Ok(ResolvedTraceEnvironment {
                kind: EnvironmentRecipe::PinchBench,
                backend: ToolExecutionBackend::Docker,
                image: pinch_image.into(),
                // The canonical scenario requires the audited platform so runtime
                // can apply its build-provenance and capability checks. Custom
                // replay images outside the scenario retain the portable path.
                platform: is_scenario.then(|| "linux/amd64".to_string()),
                workspace: WorkspaceSpec {
                    files: Vec::new(),
                    workdir: "/workspace".into(),
                    // The docker backend keeps the upstream OpenLAB docker
                    // environment's login-shell default (`["bash", "-lc"]`);
                    // the digest-pinned replay image's profile chain is
                    // silent, so startup output never reaches the command
                    // wire.
                    interpreter: vec!["bash".into(), "-lc".into()],
                    mount_workspace: true,
                    command_timeout_ns: command_timeout
                        .resolve(DEFAULT_PINCHBENCH_COMMAND_TIMEOUT_NS),
                },
                lifecycle,
                user: None,
                environment: std::collections::BTreeMap::new(),
                resources: None,
                network: crate::graph::tools::RestoredNetwork::Disabled,
            })
        }
        "swebench" => {
            let image = swe_image(metadata).or_else(|| {
                (!is_scenario)
                    .then(|| {
                        tool_image
                            .filter(|image| !image.trim().is_empty())
                            .map(str::to_owned)
                    })
                    .flatten()
            });
            let backend = if image.is_some() {
                ToolExecutionBackend::Docker
            } else if is_scenario {
                return Err(TraceEnvironmentError::new(format!(
                    "SWE-Bench task {:?} has no resolved image",
                    task.task_id
                )));
            } else if !allow_host_tools {
                return Err(refuse_host_tools("SWE-Bench"));
            } else {
                ToolExecutionBackend::Local
            };
            Ok(ResolvedTraceEnvironment {
                kind: EnvironmentRecipe::SweBench,
                backend,
                image: image.unwrap_or_default(),
                platform: None,
                workspace: WorkspaceSpec::image_native(
                    "/testbed",
                    vec!["bash".into(), "-c".into()],
                    command_timeout.resolve(DEFAULT_SWEBENCH_COMMAND_TIMEOUT_NS),
                ),
                lifecycle,
                user: None,
                environment: std::collections::BTreeMap::new(),
                resources: None,
                network: crate::graph::tools::RestoredNetwork::Disabled,
            })
        }
        "aiperf_trajectory" | "harbor_atif" => {
            // Imported shell sessions record no task environment of their own
            // (eval run trials restore theirs through the eval_run binding,
            // not this recipe). Precedence: an image the recording itself
            // names, then the operator-supplied tool image; without an image
            // the local backend needs the explicit host-tools opt-in, and the
            // executed identity is reported honestly either way.
            let image = swe_image(metadata).or_else(|| {
                tool_image
                    .filter(|image| !image.trim().is_empty())
                    .map(str::to_owned)
            });
            let backend = match image.as_ref() {
                Some(_) => ToolExecutionBackend::Docker,
                None if allow_host_tools => ToolExecutionBackend::Local,
                None => return Err(refuse_host_tools("an imported shell session")),
            };
            Ok(ResolvedTraceEnvironment {
                kind: EnvironmentRecipe::Imported,
                backend,
                image: image.unwrap_or_default(),
                platform: None,
                workspace: WorkspaceSpec::image_native(
                    "/workspace",
                    vec!["bash".into(), "-c".into()],
                    command_timeout.resolve(DEFAULT_SWEBENCH_COMMAND_TIMEOUT_NS),
                ),
                lifecycle,
                user: None,
                environment: std::collections::BTreeMap::new(),
                resources: None,
                network: crate::graph::tools::RestoredNetwork::Disabled,
            })
        }
        adapter => Err(TraceEnvironmentError::new(format!(
            "recorded environment has no recipe for adapter {adapter:?}"
        ))),
    }
}

fn swe_image(metadata: &RecordedAgentMetadata) -> Option<String> {
    non_empty(metadata.docker_image.as_deref())
        .or_else(|| nested_string(metadata, "image_name"))
        .or_else(|| nested_string(metadata, "docker_image"))
        .or_else(|| {
            nested_string(metadata, "instance_id")
                .map(|instance_id| format!("swebench/sweb.eval.x86_64.{instance_id}:latest"))
        })
}

fn nested_string(metadata: &RecordedAgentMetadata, key: &str) -> Option<String> {
    metadata
        .instance
        .as_ref()?
        .as_object()?
        .get(key)?
        .as_str()
        .and_then(|value| non_empty(Some(value)))
}

fn non_empty(value: Option<&str>) -> Option<String> {
    value
        .filter(|value| !value.trim().is_empty())
        .map(str::to_owned)
}
