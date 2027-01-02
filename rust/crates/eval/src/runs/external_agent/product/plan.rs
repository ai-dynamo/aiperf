// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact typed terminal-plan publication and held-byte correspondence, without private lookup.

use super::*;
use crate::execution::task::source_identity::TaskSourceIdentity;
use crate::runs::run_plan::{
    ownership::DirectRunOwner,
    terminal::{TerminalPlanInputs, TerminalPlanSource, TerminalPlanV1},
};
use std::path::Path;

fn plan_source(source: &TaskSourceIdentity) -> TerminalPlanSource {
    TerminalPlanSource {
        name: source.name.clone(),
        ordinal: source.ordinal,
        dataset_name: source.dataset_name.clone(),
        lock_sha256: source.lock_sha256.clone(),
        selection_sha256: source.selection_sha256.clone(),
        harbor_sha256: source.harbor_sha256.clone(),
        source_digest: source.source_digest.clone(),
        normalized_package_digest: source.normalized_package_digest.clone(),
    }
}

pub(super) fn read_and_validate_plan(
    config: &EvalRunConfig,
    source: &TaskSourceIdentity,
    policy: &TerminalPolicyV1,
    runtime: &TerminalRuntimeV1,
    trial: &ResolvedTrial,
    owner: &DirectRunOwner,
) -> Result<(TerminalPlanV1, ArtifactDigest)> {
    // Digest and semantics consume these same original descriptor-held bytes.
    let bytes = owner.plan_bytes()?;
    let plan = TerminalPlanV1::from_slice(&bytes)?;
    let fields = plan.fields();
    if fields.configuration_schema != config.schema
        || fields.source != plan_source(source)
        || &fields.policy != policy
        || &fields.runtime != runtime
        || &fields.trial != trial.trial()
    {
        bail!("terminal plan differs from its original prepared product inputs");
    }
    Ok((plan, ArtifactDigest::from_bytes(&bytes)))
}

impl PreparedTerminalRun {
    /// Writes the descriptive typed plan from this original preparation, never configuration serialization.
    /// Visibility is an explicit operator reporting choice, not a provider or execution capability.
    pub fn write_terminal_plan(
        &self,
        root: &Path,
        is_public: bool,
        input_archive: Option<crate::runs::run_plan::terminal_inputs::TerminalInputIdentity>,
    ) -> Result<TerminalPlanV1> {
        crate::runs::run_plan::terminal::write_terminal_plan(
            root,
            TerminalPlanInputs {
                input_archive,
                configuration_schema: self.config.schema.clone(),
                source: plan_source(&self.source),
                is_public,
                policy: self.policy.clone(),
                runtime: self.runtime.clone(),
                trial: self.trial.trial().clone(),
            },
        )
    }

    /// Validates actual held plan bytes against this original preparation without resolving private inputs.
    #[cfg(any(test, feature = "test-util"))]
    pub fn validate_terminal_plan(&self, owner: &DirectRunOwner) -> Result<TerminalPlanV1> {
        read_and_validate_plan(
            &self.config,
            &self.source,
            &self.policy,
            &self.runtime,
            &self.trial,
            owner,
        )
        .map(|(plan, _)| plan)
    }
}
