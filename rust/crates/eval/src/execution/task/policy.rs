// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared verification authority and effective phase-network decisions.

use crate::capture::run_config::SandboxConfig;
use crate::execution::task::harbor::{BoundHarborTask, VerifyStage};
use crate::model::core::verification::VerificationAuthority;
use crate::model::wire::policy::{PhaseNetwork, TrialNetworks, VerifierEgress, VerifyMode};
use crate::model::wire::task::topology::{ComposeNetworkPolicy, HarborComposeTopology};

/// Resolves grading inputs without imposing Git on Harbor's shared or separate modes.
pub fn verification_authority(
    has_separate_verifier: bool,
    mode: VerifyMode,
) -> Result<VerificationAuthority, String> {
    if has_separate_verifier {
        if mode == VerifyMode::InPlace {
            return Err("in_place conflicts with the task's separate verifier".to_owned());
        }
        return Ok(VerificationAuthority::DeclaredArtifacts);
    }
    Ok(match mode {
        VerifyMode::Authored | VerifyMode::InPlace => VerificationAuthority::LiveEnvironment,
        VerifyMode::Fresh => VerificationAuthority::FrozenPatch,
    })
}

/// Resolves a trial's networks from the task's authored policies and the
/// operator's sandbox. Fails closed when the trial would need a container
/// to change network: `in_place` verification runs the verifier in the agent
/// container, so its network must equal the agent's, and AIPerf has no
/// mechanism that switches a container's network between phases.
///
/// Each phase uses its own retained topology; shared verification retains the
/// agent's topology. On Kubernetes the ordinary single-container profile has no network-isolation
/// mechanism (pinned Harbor's direct GKE advertises no `disable_internet`
/// capability), so a non-public phase network is admitted only through the
/// privileged DinD Compose profile whose retained topology posture already
/// carries that network: the provider stages the pinned main-only
/// `network_mode: none` overlay last over the authored compose documents.
pub fn attempt_networks(
    task: &BoundHarborTask,
    sandbox: &SandboxConfig,
) -> Result<TrialNetworks, String> {
    let mut verifier_topology = task
        .verifier_topology(&VerifyStage::enter())
        .map_err(|error| error.to_string())?;
    if let Some(request) = verifier_topology.as_mut()
        && sandbox.verifier_egress != VerifierEgress::Authored
    {
        request.topology.network = ComposeNetworkPolicy::NoNetwork;
    }
    let agent_topology = task.topology().map(|request| &request.topology);
    let verifier_topology = if task.verifier.is_some() {
        verifier_topology.as_ref().map(|request| &request.topology)
    } else {
        agent_topology
    };
    phase_networks(
        &task.manifest.name,
        TrialNetworks {
            agent: task.manifest.agent_network,
            verifier: task.manifest.verifier_network,
        },
        agent_topology,
        verifier_topology,
        verification_authority(task.verifier.is_some(), sandbox.verify)?,
        sandbox,
    )
}

/// Resolves effective networks from authored phase facts and retained topology.
pub fn phase_networks(
    task_name: &str,
    authored_networks: TrialNetworks,
    agent_topology: Option<&HarborComposeTopology>,
    verifier_topology: Option<&HarborComposeTopology>,
    authority: VerificationAuthority,
    sandbox: &SandboxConfig,
) -> Result<TrialNetworks, String> {
    let verifier = match sandbox.verifier_egress {
        VerifierEgress::Authored => authored_networks.verifier,
        VerifierEgress::None | VerifierEgress::OfflinePrewarmed => PhaseNetwork::NoNetwork,
    };
    let networks = TrialNetworks {
        agent: authored_networks.agent,
        verifier,
    };
    if authority == VerificationAuthority::LiveEnvironment && networks.agent != networks.verifier {
        return Err(format!(
            "task {:?}: authored shared/in_place verification runs the verifier in the agent container, whose \
             {} network cannot become {} (verifier_egress: {}); use verify: fresh",
            task_name,
            networks.agent.label(),
            networks.verifier.label(),
            sandbox.verifier_egress.label(),
        ));
    }
    if sandbox.backend == crate::capture::run_config::SandboxBackend::Kubernetes {
        let posture = |network: PhaseNetwork| match network {
            PhaseNetwork::Public => ComposeNetworkPolicy::Public,
            PhaseNetwork::NoNetwork => ComposeNetworkPolicy::NoNetwork,
        };
        let enforced =
            |network: PhaseNetwork, topology: Option<&HarborComposeTopology>| match topology {
                // The DinD Compose profile enforces exactly its retained posture:
                // the pinned main-only `network_mode: none` overlay is staged and
                // ordered last over the authored documents, or (public posture) no
                // isolation is requested. Any other phase network would silently
                // run wider or narrower than authored.
                Some(topology) => posture(network) == topology.network,
                // The ordinary single-container profile has no network isolation
                // mechanism (pinned Harbor's direct GKE advertises no
                // disable_internet capability).
                None => network == PhaseNetwork::Public,
            };
        if !enforced(networks.agent, agent_topology)
            || !enforced(networks.verifier, verifier_topology)
        {
            return Err(format!(
                "task {:?}: Kubernetes phase networks must equal the isolation the task's \
                 profile actually enforces: public on the ordinary single-container profile, \
                 or the DinD Compose topology's retained posture through the main-service \
                 overlay (agent: {}, verifier: {})",
                task_name,
                networks.agent.label(),
                networks.verifier.label(),
            ));
        }
    }
    Ok(networks)
}
