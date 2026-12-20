// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Direct Docker coordinator coverage.

use std::fs;
use std::path::{Path, PathBuf};

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::docker::DockerProcessSandbox;
use aiperf_eval::execution::contracts::{HarborCompletedEvaluation, HarborSandboxRecipe};
use aiperf_eval::execution::semantic::{PairedComparisonSpec, PairedMeasurements};
use aiperf_eval::execution::{
    HarborEvaluationCoordinator, HarborLifecycleAgentContract, HarborLifecycleRequest,
    HarborLifecycleScoreRequest,
};
use aiperf_eval::model::core::identity::{
    AgentVariantRef, ModelIdentity, PolicyIdentity, RuntimeIdentity,
};
use aiperf_eval::model::core::{TrialId, TrialLimits};
use aiperf_eval::model::wire::verifier::VerifierMode;
use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

fn fixture(root: &Path, name: &str) -> PathBuf {
    let task = root.join(name);
    fs::create_dir_all(task.join("environment")).unwrap();
    fs::create_dir_all(task.join("tests")).unwrap();
    fs::write(
        task.join("task.toml"),
        format!("schema_version = \"1.0\"\nartifacts = [\"/results/patch.diff\"]\n[task]\nname = \"harbor-p0-{name}\"\n[environment]\nworkdir = \"/work\"\n[verifier]\nenvironment_mode = \"separate\"\n"),
    )
    .unwrap();
    fs::write(task.join("instruction.md"), "Produce the patch.\n").unwrap();
    fs::write(
        task.join("environment/Dockerfile"),
        "FROM alpine:3.20\nRUN mkdir -p /work /results /logs/verifier && printf '#!/bin/sh\\nprintf installed-patch > /results/patch.diff\\n' > /usr/local/bin/aiperf-task-agent && chmod +x /usr/local/bin/aiperf-task-agent\n",
    )
    .unwrap();
    fs::write(
        task.join("tests/test.sh"),
        "test -s /work/patch.diff\nprintf '{\"reward\":1.0,\"quality\":0.75}' > /logs/verifier/reward.json\n",
    )
    .unwrap();
    task
}

fn execute(source: &Path, trial_id: &str, external: Option<&str>) -> HarborCompletedEvaluation {
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(source.to_string_lossy()).unwrap())
        .unwrap();
    let (contract, command) = match external {
        Some(patch) => (
            HarborLifecycleAgentContract::External,
            vec![
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                format!("printf '{patch}' > /results/patch.diff"),
            ],
        ),
        None => (
            HarborLifecycleAgentContract::Installed,
            imported.package.agent_command().to_vec(),
        ),
    };
    let request = HarborLifecycleRequest {
        version: 1,
        agent_variant: AgentVariantRef::new("native-agent").unwrap(),
        model: ModelIdentity::new("native", "docker").unwrap(),
        seed: 7,
        policy: PolicyIdentity::new(ArtifactDigest::from_bytes(b"native-p0-policy")),
        runtime: RuntimeIdentity::new("native-docker").unwrap(),
        budget: TrialLimits::new(30.0, 30.0).unwrap(),
        trial_id: TrialId::new(trial_id).unwrap(),
        agent_contract: contract,
        command: command.clone(),
        initial_score: HarborLifecycleScoreRequest {
            metric: "reward".to_owned(),
            rationale: ArtifactDigest::from_bytes(b"initial score rationale"),
        },
        regrade: HarborLifecycleScoreRequest {
            metric: "quality".to_owned(),
            rationale: ArtifactDigest::from_bytes(b"regrade rationale"),
        },
    };
    let trial = HarborEvaluationCoordinator::resolve_trial(&imported, &request).unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        None,
    )
    .unwrap();
    let execution = DockerProcessSandbox::new()
        .execute(&recipe, &imported.package, &command, VerifierMode::Separate)
        .unwrap();
    HarborEvaluationCoordinator::complete_trial(imported, trial, &command, execution, &request)
        .unwrap()
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn native_coordinator_executes_installed_and_external_agents_with_score_lineage_and_pairing() {
    let temporary = tempfile::tempdir().unwrap();
    let installed_task = fixture(temporary.path(), "installed");
    let external_task = fixture(temporary.path(), "external");
    let installed = execute(&installed_task, "installed-attempt", None);
    let external = execute(&external_task, "external-attempt", Some("external-patch"));
    let paired_candidate = execute(&installed_task, "paired-attempt", Some("installed-patch"));

    assert_eq!(installed.imported.task.id.as_str(), "harbor-p0-installed");
    assert_eq!(installed.trial.task, installed.imported.task);
    assert_eq!(
        installed.imported.package.declared_artifacts(),
        ["/results/patch.diff"]
    );
    assert_eq!(installed.verifier_result.evidence.len(), 1);
    assert_eq!(
        installed.verifier_result.evidence,
        installed.initial_score.evidence
    );
    assert_eq!(
        installed.verifier_result.evidence[0],
        ArtifactDigest::from_bytes(b"installed-patch")
    );
    assert_eq!(installed.initial_score.value, 1.0);
    assert_eq!(installed.regraded_score.value, 0.75);
    assert_eq!(
        installed.regraded_score.predecessor,
        Some(installed.initial_score.identity_digest())
    );
    // The Docker path binds image evidence, so its lineage carries two sandbox
    // events: the source digest, then the image identity.
    assert_eq!(
        installed
            .evidence
            .iter()
            .map(|event| (event.sequence, event.kind.as_str(), event.trial_id.as_str()))
            .collect::<Vec<_>>(),
        vec![
            (0, "sandbox", "installed-attempt"),
            (1, "sandbox", "installed-attempt"),
            (2, "agent", "installed-attempt"),
            (3, "artifact", "installed-attempt"),
            (4, "evaluator", "installed-attempt"),
        ]
    );
    assert_eq!(external.imported.task.id.as_str(), "harbor-p0-external");
    assert_eq!(external.initial_score.value, 1.0);
    assert_eq!(
        external.verifier_result.evidence[0],
        ArtifactDigest::from_bytes(b"external-patch")
    );
    let spec = PairedComparisonSpec::new(
        installed.trial.task.digest.as_str(),
        "native:docker",
        7,
        installed.trial.policy.digest().as_str(),
        installed.trial.environment.as_str(),
        60,
    )
    .unwrap();
    let report = HarborEvaluationCoordinator::compare_completed(
        (
            &installed,
            PairedMeasurements::new(0.75, 1.0, 1.0, 1.0, 1, 0).unwrap(),
        ),
        (
            &paired_candidate,
            PairedMeasurements::new(0.75, 0.5, 0.5, 0.5, 1, 0).unwrap(),
        ),
        &spec,
    )
    .unwrap();
    assert_eq!(report.quality_delta(), 0.0);
    assert_eq!(report.cost_delta(), -0.5);
}
