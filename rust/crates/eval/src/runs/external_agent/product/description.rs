// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared effect-free terminal description assembly; no environment reads or sealed preparation.

use super::*;

/// Explicit inputs to effect-free description; never a sealed execution capability.
pub struct DescriptionInputs<'a> {
    /// Original authoring configuration, never serialized here.
    pub config: &'a EvalRunConfig,
    /// Original import and retained source/image selection.
    pub task: &'a TerminalTaskInputs,
    /// Descriptive mechanism observations, not launch authority.
    pub mechanism: TaskMechanismFacts,
    /// Caller-retained direct-run namespace.
    pub namespace: EvalRunId,
    /// Retained qualification only; this function resolves no private variables.
    pub has_opaque_environment: bool,
    /// Explicit retained implementation version.
    pub implementation_package_version: &'a str,
}

/// Pure resolved projections, without environment lookup, publication or preparation.
pub struct TerminalDescription {
    /// Exact structural policy without resolved private values.
    pub policy: TerminalPolicyV1,
    /// Resolved timing and descriptive mechanism facts.
    pub runtime: TerminalRuntimeV1,
    /// Direct singleton identity, not task admission or process authority.
    pub trial: ResolvedTrial,
}

/// Assembles original terminal projections without effects or sealed Driver preparation.
pub fn resolve_description(inputs: DescriptionInputs<'_>) -> Result<TerminalDescription> {
    let DescriptionInputs {
        config,
        task,
        mechanism,
        namespace,
        has_opaque_environment,
        implementation_package_version,
    } = inputs;

    let TerminalTaskInputs {
        imported,
        source,
        prepared_images,
    } = task;
    config.validate_terminal_product()?;
    config.agent.external()?;
    if config.agent.provider.is_some() || config.agent.command.is_some() {
        bail!(
            "terminal package Driver cannot be replaced by an installed provider or command override"
        );
    }
    if config.endpoint_profiles.len() != 1 {
        bail!("terminal product requires one configured model/profile label");
    }
    let (profile_id, profile) = config
        .endpoint_profiles
        .iter()
        .next()
        .context("missing terminal model/profile label")?;
    let sandbox = config
        .sandbox
        .as_ref()
        .context("terminal product requires task sandbox configuration")?;
    if sandbox.image_ledger.is_some() != prepared_images.is_some() {
        bail!("terminal image-ledger configuration differs from retained selection");
    }
    if !source.matches_imported(imported) {
        bail!("terminal member identity differs from original imported task");
    }
    let verifier_metadata =
        crate::execution::task::selection::separate_verifier_metadata(&imported.package)?;
    if let Some(images) = prepared_images {
        images.validate_inputs(source, verifier_metadata.as_ref(), None)?;
    }
    if !sandbox.extra_docker_compose.is_empty() {
        bail!("terminal product does not support Compose overlays");
    }
    binding::validate_keyless_environment(config.agent.env.keys().map(String::as_str))?;
    binding::validate_terminal_package_shape(imported)?;
    binding::admit_task(imported)?;
    binding::require_terminal_protocol_support(mechanism.supports_agent_protocol)?;
    match mechanism.backend {
        TaskMechanismBackend::Container(TaskBackendClass::Docker)
            if sandbox.backend == SandboxBackend::Kubernetes =>
        {
            bail!("selected terminal mechanism differs from sandbox backend")
        }
        TaskMechanismBackend::Container(TaskBackendClass::Kubernetes)
            if sandbox.backend != SandboxBackend::Kubernetes =>
        {
            bail!("selected terminal mechanism differs from sandbox backend")
        }
        _ => {}
    }
    let package = &imported.package;
    let native = package
        .native_graph()
        .context("missing terminal package profile")?;
    let driver_adapter = native
        .driver_adapter()
        .context("missing selected terminal Driver")?;
    crate::runs::external_agent::terminal::select_external_driver(native)?;
    let plan = package.execution_plan();
    let authority = policy::verification_authority(
        plan.verifier().mode() == VerifierMode::Separate,
        sandbox.verify,
    )
    .map_err(anyhow::Error::msg)?;
    let (agent_network, verifier_network) =
        crate::execution::task::harbor::authored_phase_networks(plan)
            .map_err(anyhow::Error::msg)?;
    let networks = policy::phase_networks(
        package.id(),
        crate::model::wire::policy::TrialNetworks {
            agent: agent_network,
            verifier: verifier_network,
        },
        None,
        None,
        authority,
        sandbox,
    )
    .map_err(anyhow::Error::msg)?;
    let (authored_agent, authored_verifier) = timing::authored_timeouts(package);
    let multipliers = config.run.as_ref().and_then(|run| run.timeout_multipliers);
    let outer = timing::agent_allowance(config, authored_agent)?
        .context("terminal product requires a finite outer Agent allowance")?;
    let driver = outer;
    let verifier = timing::verifier_allowance(
        timing::verifier_timeout_override(authored_verifier, multipliers)?.or(authored_verifier),
    );
    let advisory = package
        .provenance()
        .map(|provenance| provenance.advisory_environment)
        .unwrap_or_default();
    let build_override =
        timing::environment_build_timeout_override(advisory.build_timeout, multipliers)?;
    let budgets =
        config.resolve_budgets(advisory.startup_timeout.map(|time| time.as_secs_f64()))?;
    let runtime = TerminalRuntimeV1::new(
        mechanism,
        budgets,
        implementation_package_version.to_owned(),
    )?;
    // The original environment-resolution qualification is supplied without any lookup.

    let has_opaque_inputs = has_opaque_environment
        || (sandbox.image.is_some() && prepared_images.is_none())
        || sandbox.workdir.is_some();
    let ledger_image =
        prepared_images
            .as_ref()
            .map(|images| TerminalImageSelection::PreparedLedger {
                entry_sha256: images.entry_sha256().to_owned(),
            });
    let agent_image = if let Some(image) = &ledger_image {
        image.clone()
    } else {
        match sandbox.image.as_ref() {
            Some(_) => TerminalImageSelection::OperatorOverride,
            None => {
                let source = selected_agent_image_source(package, sandbox.force_build)?;
                TerminalImageSelection::PackageSource {
                    source_kind: source.kind(),
                    source_digest: source.digest().clone(),
                }
            }
        }
    };
    let verifier_source = plan.verifier().environment().image_source();
    let fields = TerminalPolicyFields {
        version: 1,
        source_digest: package.source_digest(),
        package_digest: package.identity_digest(),
        task: imported.task.clone(),
        operator_model_label: ModelIdentity::new(profile_id.clone(), profile.model.clone())?,
        profile: native.profile(),
        driver_adapter: driver_adapter.id.clone(),
        driver_role: driver_adapter.role,
        factory_selector: native
            .external_driver_factory_id()
            .context("missing terminal selector")?
            .clone(),
        executable_source_digest: native.executable_source_digest().clone(),
        requested_verify: sandbox.verify,
        requested_verifier_egress: sandbox.verifier_egress,
        verifier_mode: plan.verifier().mode(),
        verification_authority: authority,
        agent_network: networks.agent.into(),
        verifier_network: networks.verifier.into(),
        outer_agent_seconds: outer.as_secs_f64(),
        driver_seconds: driver.as_secs_f64(),
        verifier_seconds: verifier.as_secs_f64(),
        environment_build_override_seconds: build_override.map(|duration| duration.as_secs_f64()),
        force_build: sandbox.force_build,
        agent_image,
        verifier_image: ledger_image.unwrap_or_else(|| TerminalImageSelection::PackageSource {
            source_kind: verifier_source.kind(),
            source_digest: verifier_source.digest().clone(),
        }),
        agent_workdir: workdir_projection(select_workdir(
            sandbox.workdir.as_deref(),
            plan.environment().workdir(),
        )),
        verifier_workdir: if prepared_images.is_some() {
            TerminalWorkdirSelection::PreparedLedger
        } else {
            workdir_projection(select_workdir(
                None,
                plan.verifier().environment().workdir(),
            ))
        },
        requested_raw_capture: config.capture.as_ref().and_then(|capture| capture.raw),
        capture_contract: TerminalCaptureContract::KeylessNoSidecarMissing,
        effective_inputs: if has_opaque_inputs {
            TerminalInputQualification::OpaqueRunScopedInputs {
                namespace: namespace.digest().clone(),
            }
        } else {
            TerminalInputQualification::AuthoredInputsOnly
        },
    };
    let policy = TerminalPolicyV1::try_from(fields)?;
    let trial = TrialDefinition::new(
        imported.task.clone(),
        AgentVariantRef::new(driver_adapter.id.as_str())?,
        policy.fields().operator_model_label.clone(),
        config.run.as_ref().map_or(0, |run| run.seed),
        PolicyIdentity::new(policy.identity_digest()),
        TrialLimits {
            execution_seconds: driver.as_secs_f64(),
            verifier_seconds: verifier.as_secs_f64(),
        },
        ArtifactDigest::parse(package.environment())?,
        ArtifactDigest::parse(package.verifier())?,
        RuntimeIdentity::new(format!(
            "aiperf-eval-terminal-runtime-v1:{}",
            runtime.identity_digest().as_str()
        ))?,
    )?;
    let trial = ResolvedTrial::direct_external(
        imported.clone(),
        trial,
        namespace,
        crate::model::wire::external_driver::ExternalDriverAllowance::ResolvedAgent {
            allowance: outer,
        },
    )?;

    Ok(TerminalDescription {
        policy,
        runtime,
        trial,
    })
}
