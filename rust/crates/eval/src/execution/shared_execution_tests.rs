// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared verifier execution receipts exercised through the Harbor evaluation coordinator.

use super::*;
use crate::model::wire::evidence::{EvidenceEvent, EvidenceKind};
use crate::model::wire::plan::ProviderCapabilities;
use crate::model::wire::verifier::RewardDocument;
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

struct ImageRuntime;

impl DockerRuntime for ImageRuntime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
    }
    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn build_image_id(&self, _: &DockerBuildRequest) -> Result<String, EvalExecutionError> {
        Ok(format!("sha256:{}", "a".repeat(64)))
    }
    fn inspect_local_image(
        &self,
        _: &str,
        _: std::time::Duration,
    ) -> Result<crate::execution::DockerLocalImageIdentity, EvalExecutionError> {
        Ok(crate::execution::DockerLocalImageIdentity::new(
            format!("sha256:{}", "a".repeat(64)),
            "linux".to_owned(),
            "amd64".to_owned(),
        ))
    }
    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        panic!("unexpected test case")
    }
    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        panic!("unexpected test case")
    }
    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        panic!("unexpected test case")
    }
    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("unexpected test case")
    }
    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        panic!("unexpected test case")
    }
}

fn trial() -> TrialDefinition {
    TrialDefinition::new(
        EvalTaskRef::new("task", ArtifactDigest::from_bytes(b"task")).unwrap(),
        AgentVariantRef::new("live").unwrap(),
        ModelIdentity::new("provider", "model").unwrap(),
        1,
        PolicyIdentity::new(ArtifactDigest::from_bytes(b"policy")),
        TrialLimits::new(3.0, 3.0).unwrap(),
        ArtifactDigest::from_bytes(b"environment"),
        ArtifactDigest::from_bytes(b"verifier"),
        RuntimeIdentity::new("runtime").unwrap(),
    )
    .unwrap()
}

fn receipt(
    value: f64,
    raw: &[u8],
    artifacts: Vec<(String, ArtifactDigest)>,
) -> SharedVerifierExecutionReceiptV1 {
    let source = ArtifactDigest::from_bytes(b"source");
    let image = crate::execution::freeze_docker_image_identity(
        &ImageRuntime,
        &DockerBuildRequest::new(["build", "--tag", "trial:tag", "/source"]),
        "trial:tag",
        &source,
        "linux",
        "amd64",
    )
    .unwrap();
    SharedVerifierExecutionReceiptV1::from_completed_shared_execution(
        &trial(),
        TrialId::new("trial").unwrap(),
        source,
        &image,
        "tests",
        SharedVerifierExecutionReceiptV1::materialized_collection(&artifacts).unwrap(),
        ArtifactDigest::from_bytes(b"completed-agent"),
        1,
        ArtifactDigest::from_bytes(raw),
        false,
        &RewardDocument::parse(None, Some(value.to_string().as_bytes())).unwrap(),
    )
    .unwrap()
}

#[test]
fn coordinator_preserves_shared_zero_and_refuses_foreign_execution() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join("environment")).unwrap();
    std::fs::create_dir_all(root.path().join("tests")).unwrap();
    for (path, contents) in [
        ("task.toml", "schema_version = \"1.0\"\n"),
        ("instruction.md", "Solve the fixture task."),
        ("environment/Dockerfile", "FROM scratch\n"),
        ("tests/test.sh", "#!/bin/sh\nexit 1\n"),
    ] {
        std::fs::write(root.path().join(path), contents).unwrap();
    }
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(root.path().display().to_string()).unwrap())
        .unwrap();
    assert!(imported.package.native_graph().is_none());
    let score = HarborLifecycleScoreRequest {
        metric: "reward".to_owned(),
        rationale: ArtifactDigest::from_bytes(b"rationale"),
    };
    let request = HarborLifecycleRequest {
        version: 1,
        agent_variant: AgentVariantRef::new("live").unwrap(),
        model: ModelIdentity::new("provider", "model").unwrap(),
        seed: 1,
        policy: PolicyIdentity::new(ArtifactDigest::from_bytes(b"policy")),
        runtime: RuntimeIdentity::new("runtime").unwrap(),
        trial_id: TrialId::new("trial").unwrap(),
        budget: TrialLimits::new(3.0, 3.0).unwrap(),
        agent_contract: HarborLifecycleAgentContract::NativeGraph,
        command: vec!["host-live-control".to_owned()],
        initial_score: score.clone(),
        regrade: score,
    };
    let trial = HarborEvaluationCoordinator::resolve_trial(&imported, &request).unwrap();
    let source = imported.report.source_digest.clone();
    let image = crate::execution::freeze_docker_image_identity(
        &ImageRuntime,
        &DockerBuildRequest::new(["build", "--tag", "trial:tag", "/source"]),
        "trial:tag",
        &source,
        "linux",
        "amd64",
    )
    .unwrap();
    let reward = RewardDocument::parse(None, Some(b"0")).unwrap();
    let receipt = SharedVerifierExecutionReceiptV1::from_completed_shared_execution(
        &trial,
        request.trial_id.clone(),
        source,
        &image,
        imported.package.execution_plan().steps()[0].verifier_test_root(),
        SharedVerifierExecutionReceiptV1::materialized_collection(&[]).unwrap(),
        ArtifactDigest::from_bytes(b"completed-agent"),
        1,
        ArtifactDigest::from_bytes(b"0"),
        false,
        &reward,
    )
    .unwrap();
    let execution = LocalExecutionResult {
        artifacts: Vec::new(),
        reward,
        verifier: trial.verifier.clone(),
        image_binding: Some(image),
        shared_execution_receipt: Some(receipt.clone()),
        verifier_output: None,
    };
    let completed = HarborEvaluationCoordinator::complete_trial(
        imported.clone(),
        trial.clone(),
        &request.command,
        execution.clone(),
        &request,
    )
    .unwrap();
    assert_eq!(completed.verifier_result.reward.metrics["reward"], 0.0);
    assert_eq!(completed.imported, imported);
    assert!(completed.evidence.iter().any(|event| {
        event.kind == EvidenceKind::Evaluator && event.payload == *receipt.identity_digest()
    }));
    assert!(
        completed
            .evidence
            .windows(2)
            .all(|pair| pair[0].sequence < pair[1].sequence)
    );
    let frozen = completed.freeze().unwrap();
    assert_eq!(frozen.verifier_execution_receipt().unwrap(), &receipt);
    assert_eq!(receipt.workspace_scope(), "shared_unisolated");
    for mutation in 0..3 {
        let mut changed_trial = trial.clone();
        let mut changed_execution = execution.clone();
        let mut changed_request = request.clone();
        match mutation {
            0 => changed_trial.seed += 1,
            1 => changed_request.trial_id = TrialId::new("foreign-trial").unwrap(),
            _ => {
                changed_execution
                    .reward
                    .metrics
                    .insert("reward".to_owned(), 1.0);
            }
        }
        assert!(
            HarborEvaluationCoordinator::complete_trial(
                imported.clone(),
                changed_trial,
                &changed_request.command,
                changed_execution,
                &changed_request,
            )
            .is_err()
        );
    }
}

fn result(receipt: SharedVerifierExecutionReceiptV1, value: f64) -> VerifierResult {
    VerifierResult::from_shared_execution(
        receipt,
        RewardDocument::parse(None, Some(value.to_string().as_bytes())).unwrap(),
        ArtifactDigest::from_bytes(b"rationale"),
    )
    .unwrap()
}

fn scores(result: &VerifierResult) -> Vec<ScoreVersion> {
    let initial = ScoreVersion::initial(
        result.trial_id.clone(),
        result.verifier.clone(),
        result.score_evidence().unwrap(),
        "reward",
        result.reward.metrics["reward"],
        result.rationale.clone(),
    )
    .unwrap();
    let revised =
        regrade(RegradeRequest::new(initial.clone(), result.clone(), "reward").unwrap()).unwrap();
    vec![initial, revised]
}

fn freeze(
    result: VerifierResult,
    trial_definition_digest: ArtifactDigest,
) -> Result<FrozenTrialBundle, FrozenTrialError> {
    let lineage = scores(&result);
    let lifecycle = vec![EvidenceEvent::new(
        result.trial_id.clone(),
        0,
        EvidenceKind::Evaluator,
        ArtifactDigest::from_bytes(b"lifecycle"),
        None,
    )];
    FrozenTrialBundle::new(trial_definition_digest, result, lifecycle, lineage)
}

#[test]
fn empty_shared_inputs_freeze_actual_zero_or_one_reward_without_isolation_claim() {
    for value in [0.0, 1.0] {
        let receipt = receipt(value, value.to_string().as_bytes(), vec![]);
        assert_eq!(receipt.workspace_scope(), "shared_unisolated");
        let digest = receipt.identity_digest().clone();
        let result = result(receipt, value);
        assert!(result.evidence.is_empty());
        assert_eq!(result.score_evidence().unwrap(), vec![digest]);
        let bundle = freeze(result.clone(), trial().identity_digest()).unwrap();
        assert!(bundle.verifier_input_evidence().is_empty());
        assert_eq!(bundle.selected_score().unwrap().value, value);
        assert!(bundle.verifier_execution_receipt().is_some());
        assert!(
            serde_json::from_value::<VerifierResult>(serde_json::to_value(&result).unwrap())
                .is_err()
        );
    }
    let first = receipt(0.0, b"0", vec![]);
    let second = receipt(0.0, b"0\n", vec![]);
    assert_ne!(first.identity_digest(), second.identity_digest());
    assert!(
        VerifierResult::new(
            TrialId::new("trial").unwrap(),
            trial().verifier,
            vec![],
            RewardDocument::parse(None, Some(b"0")).unwrap(),
            ArtifactDigest::from_bytes(b"rationale")
        )
        .is_err()
    );
}

#[test]
fn shared_result_mutation_and_foreign_trial_are_rejected() {
    let original = result(
        receipt(
            0.0,
            b"0",
            vec![(
                "result.txt".to_owned(),
                ArtifactDigest::from_bytes(b"result"),
            )],
        ),
        0.0,
    );
    for index in 0..4 {
        let mut changed = original.clone();
        match index {
            0 => changed.trial_id = TrialId::new("foreign").unwrap(),
            1 => changed.verifier = ArtifactDigest::from_bytes(b"foreign"),
            2 => changed.evidence.clear(),
            _ => {
                changed.reward.metrics.insert("reward".to_owned(), 1.0);
            }
        }
        assert!(changed.score_evidence().is_err());
        assert!(
            regrade(
                RegradeRequest::new(scores(&original)[0].clone(), changed.clone(), "reward")
                    .unwrap()
            )
            .is_err()
        );
        assert!(
            FrozenTrialBundle::new(
                trial().identity_digest(),
                changed,
                vec![EvidenceEvent::new(
                    original.trial_id.clone(),
                    0,
                    EvidenceKind::Evaluator,
                    ArtifactDigest::from_bytes(b"event"),
                    None
                )],
                scores(&original)
            )
            .is_err()
        );
    }
    assert_eq!(
        freeze(original, ArtifactDigest::from_bytes(b"foreign-trial")),
        Err(FrozenTrialError::InvalidSharedExecution(
            SharedVerifierExecutionReceiptError::TrialMismatch
        ))
    );
}

#[test]
fn execution_validation_binds_artifact_keys_image_attempt_and_reward() {
    let artifacts = vec![(
        "result.txt".to_owned(),
        ArtifactDigest::from_bytes(b"result"),
    )];
    let receipt = receipt(0.0, b"0", artifacts.clone());
    let source = ArtifactDigest::from_bytes(b"source");
    let image = crate::execution::freeze_docker_image_identity(
        &ImageRuntime,
        &DockerBuildRequest::new(["build", "--tag", "trial:tag", "/source"]),
        "trial:tag",
        &source,
        "linux",
        "amd64",
    )
    .unwrap();
    let execution = crate::execution::LocalExecutionResult {
        artifacts,
        reward: RewardDocument::parse(None, Some(b"0")).unwrap(),
        verifier: trial().verifier,
        image_binding: Some(image),
        shared_execution_receipt: None,
        verifier_output: None,
    };
    let trial = TrialId::new("trial").unwrap();
    receipt
        .validate_execution_result(&trial, &execution)
        .unwrap();
    let mut carried = execution.clone();
    carried.shared_execution_receipt = Some(receipt.clone());
    let rationale = ArtifactDigest::from_bytes(b"carrier rationale");
    let verifier = carried
        .verifier_result(trial.clone(), rationale.clone())
        .unwrap();
    assert_eq!(verifier.evidence, receipt.declared_evidence());
    assert_eq!(
        verifier.score_evidence().unwrap().last(),
        Some(receipt.identity_digest())
    );
    let score = carried
        .initial_score(trial.clone(), "reward", rationale.clone())
        .unwrap();
    assert_eq!(score.evidence, verifier.score_evidence().unwrap());
    assert_eq!(score.value, 0.0);
    assert!(
        carried
            .verifier_result(TrialId::new("foreign").unwrap(), rationale.clone())
            .is_err()
    );
    assert_eq!(
        receipt.validate_execution_result(&TrialId::new("foreign").unwrap(), &execution),
        Err(SharedVerifierExecutionReceiptError::TrialIdMismatch)
    );
    for index in 0..4 {
        let mut changed = execution.clone();
        let expected = match index {
            0 => {
                changed.artifacts[0].0 = "other.txt".to_owned();
                SharedVerifierExecutionReceiptError::ArtifactMismatch
            }
            1 => {
                changed.image_binding = None;
                SharedVerifierExecutionReceiptError::ImageMismatch
            }
            2 => {
                changed.verifier = ArtifactDigest::from_bytes(b"foreign");
                SharedVerifierExecutionReceiptError::VerifierMismatch
            }
            _ => {
                changed.reward.metrics.insert("reward".to_owned(), 1.0);
                SharedVerifierExecutionReceiptError::RewardMismatch
            }
        };
        assert_eq!(
            receipt.validate_execution_result(&trial, &changed),
            Err(expected)
        );
        changed.shared_execution_receipt = Some(receipt.clone());
        assert_eq!(
            changed.verifier_result(trial.clone(), rationale.clone()),
            Err(crate::execution::RegradeError::InvalidSharedExecution(
                expected
            ))
        );
        assert!(
            changed
                .initial_score(trial.clone(), "reward", rationale.clone())
                .is_err()
        );
    }
}
