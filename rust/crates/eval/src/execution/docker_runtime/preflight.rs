// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Docker enforcement preflights and Compose configuration admission.

use crate::execution::contracts::adapter_supervision::NativeGraphAdapterAuthorization;
use crate::model::wire::plan::{BenchmarkExecutionPlan, EnvironmentPlan};

use super::*;
use std::collections::BTreeMap;
use std::time::Duration;

/// Resolves the non-forgeable NativeGraph exact-profile authorization before provisioning.
///
/// Only a NativeGraph exact profile needs this boundary. The selected Docker
/// runtime supplies its actual isolation proof and the concrete host environment
/// names backing each logical model secret; this function validates both against
/// the imported package before any image build or container creation.
pub fn resolve_native_graph_adapter_authorization(
    runtime: &dyn DockerRuntime,
    package: &HarborTaskPackage,
    plan: &BenchmarkExecutionPlan,
) -> Result<Option<NativeGraphAdapterAuthorization>, EvalExecutionError> {
    let Some(native_graph) = package.native_graph() else {
        return Ok(None);
    };
    if native_graph.profile() != NativeGraphProfile::NativeGraph {
        return Ok(None);
    }
    let profile = runtime.native_graph_provider_profile_for_plan(native_graph, plan)?;
    let secret_environment = runtime.native_graph_model_secret_environment(native_graph)?;
    NativeGraphAdapterAuthorization::resolve(
        native_graph,
        runtime.capabilities(),
        profile,
        secret_environment,
    )
    .map(Some)
}

pub struct ComposePreflightRequest<'a> {
    pub runtime: &'a dyn DockerRuntime,
    pub plan: &'a BenchmarkExecutionPlan,
    pub environment: &'a EnvironmentPlan,
    pub environment_root: &'a Path,
    pub project: ComposeProjectId,
    pub project_directory: &'a Path,
    pub image_tag: &'a str,
    pub project_labels: &'a BTreeMap<String, String>,
    pub workspace: &'a Path,
    pub authored_overlay: &'a [u8],
    pub command_authority_source: Option<&'a Path>,
    pub deadline: Duration,
}

/// Runs the read-only provider configuration check for a Compose-backed plan.
///
/// Callers must pass paths below an acquired package materialization. This
/// function never builds, creates, or starts project resources.
pub fn preflight_compose_configuration(
    request: ComposePreflightRequest<'_>,
) -> Result<super::super::compose::policy::RenderedGeneratedMainCompose, EvalExecutionError> {
    preflight_docker(request.runtime, request.plan)?;
    let compose_plan = request
        .plan
        .compose()
        .ok_or(EvalExecutionError::InvalidRecipe("Compose project plan"))?;
    let authored = super::super::compose::policy::validate_authored_compose(
        request.authored_overlay,
        compose_plan,
        request.environment_root,
    )?;
    let mut rendered = super::super::compose::policy::render_generated_project_compose(
        request.image_tag,
        request.project_labels,
        request.environment,
        request.workspace,
        request.environment_root,
        &authored,
        request.authored_overlay,
    )?;
    if let Some(source) = request.command_authority_source {
        rendered.add_command_authority(source)?;
    }
    let owned_overlay = request.workspace.join("aiperf.owned.compose.yaml");
    let authored_overlay_path = request
        .project_directory
        .join(compose_plan.definition_path());
    let overlay_path = match rendered.owned_overlay() {
        Some(overlay) => {
            std::fs::write(&owned_overlay, overlay)
                .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
            owned_overlay.as_path()
        }
        None => authored_overlay_path.as_path(),
    };
    let config_request = DockerComposeConfigRequest::new(
        request.project,
        request.project_directory,
        rendered.bytes().to_vec(),
        overlay_path,
    )
    .with_deadline(request.deadline);
    let compose_runtime =
        request
            .runtime
            .compose_runtime()
            .ok_or(EvalExecutionError::UnsupportedEnforcement(
                "Docker Compose runtime",
            ))?;
    let canonical = compose_runtime.compose_config(&config_request)?;
    super::super::compose::policy::validate_provider_compose_config(
        &canonical,
        compose_plan,
        request.environment_root,
        &rendered,
        &authored,
    )?;
    Ok(rendered)
}
