// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;
use std::fs;

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::execution::contracts::{
    EvalSandboxFactory, HarborAgentContract, HarborSandboxRecipe,
};
use aiperf_eval::execution::{
    HarborEvaluationCoordinator, HarborLocalEvaluationRequest, LocalProcessSandbox,
};
use aiperf_eval::model::core::identity::{
    AgentVariantRef, ModelIdentity, PolicyIdentity, RuntimeIdentity,
};
use aiperf_eval::model::core::{TrialId, TrialLimits};
use aiperf_eval::model::wire::execution_error::{AgentCapability, EvalExecutionError};
use aiperf_eval::model::wire::verifier::{
    VerifierExecutionError, VerifierMode, VerifierSandboxFactory,
};
use aiperf_eval::source::import::{HarborSource, NativeSourceAcquirer};

struct LocalFactory {
    opened: Cell<bool>,
}

impl EvalSandboxFactory for LocalFactory {
    fn capabilities(&self) -> &[AgentCapability] {
        const CAPABILITIES: [AgentCapability; 1] = [AgentCapability::ReadOnlyBase];
        &CAPABILITIES
    }

    fn open(&self, _: &HarborSandboxRecipe) -> Result<(), EvalExecutionError> {
        self.opened.set(true);
        Ok(())
    }
}

struct UnusedVerifier;

impl VerifierSandboxFactory for UnusedVerifier {
    fn prepare(
        &self,
        _: VerifierMode,
        _: &[(String, ArtifactDigest)],
    ) -> Result<(), VerifierExecutionError> {
        unreachable!("local process execution provisions the verifier itself")
    }
}

#[test]
fn local_process_provider_rejects_separate_verifier_isolation_before_opening() {
    // This direct library refusal precedes import and provisioning.
    let temporary = tempfile::tempdir().unwrap();
    let fixture = temporary.path().join("task");
    fs::create_dir_all(fixture.join("environment")).unwrap();
    fs::create_dir_all(fixture.join("tests")).unwrap();
    fs::write(
        fixture.join("task.toml"),
        "schema_version = \"1.0\"\n[task]\nname = \"isolation\"\n",
    )
    .unwrap();
    fs::write(
        fixture.join("instruction.md"),
        "Require an isolated verifier.\n",
    )
    .unwrap();
    fs::write(fixture.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    fs::write(fixture.join("tests/test.sh"), "exit 0\n").unwrap();
    let factory = LocalFactory {
        opened: Cell::new(false),
    };
    let verifier = UnusedVerifier;
    let coordinator = HarborEvaluationCoordinator::new(&NativeSourceAcquirer, &factory, &verifier);
    let result = coordinator.execute_local(
        &LocalProcessSandbox::new(),
        HarborLocalEvaluationRequest {
            source: HarborSource::local(fixture.to_string_lossy()).unwrap(),
            recipe: HarborSandboxRecipe::new(
                "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "/work",
            )
            .unwrap(),
            contract: HarborAgentContract::installed(vec![AgentCapability::ReadOnlyBase]),
            agent_variant: AgentVariantRef::new("isolation-agent").unwrap(),
            model: ModelIdentity::new("native", "local").unwrap(),
            seed: 1,
            policy: PolicyIdentity::new(ArtifactDigest::from_bytes(b"isolation-policy")),
            runtime: RuntimeIdentity::new("native-local").unwrap(),
            budget: TrialLimits::new(10.0, 10.0).unwrap(),
            trial_id: TrialId::new("isolation-attempt").unwrap(),
            verifier_mode: VerifierMode::Separate,
            agent_command: None,
            score_metric: "reward".to_owned(),
            initial_rationale: ArtifactDigest::from_bytes(b"initial"),
            regrade_metric: "reward".to_owned(),
            regrade_rationale: ArtifactDigest::from_bytes(b"regrade"),
        },
    );
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("local process execution cannot isolate a separate verifier"),
    };

    assert_eq!(
        error.to_string(),
        "local process execution cannot provide separate verifier isolation"
    );
    assert!(!factory.opened.get());
}
