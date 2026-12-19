// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite's authored multi-step publication mechanics: per-step freeze
//! and verification-witness persistence over the trial's held custody
//! (`TrialDirectory`/`VerifyDirectory`). Every byte lands beneath the
//! held descriptors before the journaled closure is requested, so the
//! lineage-gated durable ack never covers a synthetic or pathname-reopened
//! witness. Nothing here grants recovery, runtime or grading authority;
//! recovery passes allocate generations through the scheduler, never
//! through this module.

pub mod capture;
mod closure;
#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod codec_tests;
mod frozen_inputs;
pub(crate) mod recovery;

use crate::model::wire::step::result::{ProgramAggregate, ProgramStepWitness};

use crate::model::wire::fresh_replay::StepInputSeal;
use crate::model::wire::step::identity::{StepKey, StepPublicationError};
use crate::model::wire::task::runtime::TrialKeyExecution;
use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::record::VerifyRecord;

use super::trial_worker::{TrialDirectory, VerifyDirectory};
#[cfg(all(test, unix))]
use crate::model::wire::step::result::StepVerificationWitness;

/// The per-step frozen capture directory beneath the trial directory.
fn step_capture_directory_name(ordinal: u32) -> String {
    format!("step-{ordinal}")
}

#[cfg(all(test, unix))]
use crate::runs::trial::step_witness::WITNESS_SCHEMA;

/// Seals one step's verifier report beneath the held generation custody.
#[cfg(unix)]
fn seal_step_report(
    verify: &VerifyDirectory,
    payload: &[u8],
) -> Option<aiperf_core::model::agent::trajectory::BlobRef> {
    aiperf_engine::kernel::agent::trajectory::seal_single_blob_store_at(verify.custody(), payload)
        .ok()
}

/// Seals one step's verifier report by pathname (no descriptor custody on
/// this host; no descriptor-relative guarantee is claimed).
#[cfg(not(unix))]
fn seal_step_report(
    verify: &VerifyDirectory,
    payload: &[u8],
) -> Option<aiperf_core::model::agent::trajectory::BlobRef> {
    aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(verify.path(), payload).ok()
}

/// Persists per-step frozen captures beneath the trial's held custody.
/// The trial identity comes from the held custody itself (never a
/// caller-supplied claim); the plan digest is bound at construction. A step
/// naming anything else is rejected before any write.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) struct EvalRunStepFreeze<'a, 'svc> {
    services: &'a crate::runs::trial::TrialServices<'svc>,
    cancellation: Option<&'a aiperf_workloads::agent::api::cancel::CancelLatch>,
    trial: &'a TrialDirectory,
    plan_digest: String,
    directories: &'a [StepDirectory],
}

impl<'a, 'svc> EvalRunStepFreeze<'a, 'svc> {
    /// Borrows the trial's held custody for the program's duration,
    /// binding the run's plan digest.
    fn new(
        trial: &'a TrialDirectory,
        plan_digest: &str,
        directories: &'a [StepDirectory],
        services: &'a crate::runs::trial::TrialServices<'svc>,
        cancellation: Option<&'a aiperf_workloads::agent::api::cancel::CancelLatch>,
    ) -> Self {
        EvalRunStepFreeze {
            services,
            cancellation,
            trial,
            plan_digest: plan_digest.to_owned(),
            directories,
        }
    }

    /// Persists one frozen step's original capture beneath the held trial
    /// custody and returns its real seal: the bytes exist under
    /// `step-<ordinal>/` before the seal is journaled. Hosts without
    /// descriptor custody persist beneath the trial's label and claim no
    /// descriptor-relative guarantee.
    pub(crate) async fn freeze_step_artifacts(
        &self,
        step: &StepKey,
        record: &crate::runs::trial::TrialRecord,
    ) -> Result<StepInputSeal, crate::model::wire::execution_error::EvalExecutionError> {
        // The step must name the held trial under this plan; custody is
        // never inferred from a descriptive path or a mismatched record.
        if step.attempt != *self.trial.key() || step.plan_digest != self.plan_digest {
            return Err(
                crate::model::wire::execution_error::EvalExecutionError::InvalidRecipe(
                    "step identity differs from the held trial",
                ),
            );
        }
        let name = step_capture_directory_name(step.ordinal);
        let directory = self.directories.get(step.ordinal as usize).ok_or(
            crate::model::wire::execution_error::EvalExecutionError::InvalidRecipe(
                "original step directory unavailable",
            ),
        )?;
        #[cfg(unix)]
        let seal = {
            crate::runs::trial::fresh_replay::persist_step_inputs_at(
                self.services,
                self.cancellation,
                &directory.custody,
                step,
                record,
            )
            .await
            .map_err(|error| {
                crate::model::wire::execution_error::EvalExecutionError::ArtifactCollection(
                    format!("persisting {name}: {error}"),
                )
            })?
        };
        #[cfg(not(unix))]
        let seal = {
            if record.verification_authority
                == Some(crate::model::core::verification::VerificationAuthority::FrozenPatch)
                || record.fresh_replay.is_some()
            {
                return Err(
                    crate::model::wire::execution_error::EvalExecutionError::ArtifactCollection(
                        "qualified Fresh publication requires original directory custody"
                            .to_owned(),
                    ),
                );
            }
            if let Some(patch) = &record.patch {
                directory.write("patch.diff", &patch.bytes).map_err(
                    crate::model::wire::execution_error::EvalExecutionError::ArtifactCollection,
                )?;
            }
            StepInputSeal {
                artifacts: crate::runs::trial::persist_raw_artifacts(
                    &directory.path,
                    &record.artifacts,
                )
                .map_err(|error| {
                    crate::model::wire::execution_error::EvalExecutionError::ArtifactCollection(
                        format!("persisting {name}: {error}"),
                    )
                })?,
                fresh_replay: None,
            }
        };
        frozen_inputs::publish(directory, step, record, seal.clone())
            .map_err(crate::model::wire::execution_error::EvalExecutionError::ArtifactCollection)?;
        Ok(seal)
    }
}

/// Publishes per-step verification witnesses beneath the trial's held
/// custody. The trial identity comes from the held custody itself (never
/// a caller-supplied claim); the plan digest is bound at construction. A
/// step naming anything else is rejected before any write, so the returned
/// reference always names the directory the bytes were written beneath.
pub(crate) struct EvalRunStepPublisher<'a> {
    trial: &'a TrialDirectory,
    plan_digest: String,
    witnesses: std::cell::RefCell<Vec<ProgramStepWitness>>,
    witness_rewards: std::cell::RefCell<Vec<Option<crate::model::wire::verifier::RewardDocument>>>,
    directories: &'a [StepDirectory],
}

impl<'a> EvalRunStepPublisher<'a> {
    /// Borrows the trial's held custody for the program's duration,
    /// binding the run's plan digest.
    fn new(trial: &'a TrialDirectory, plan_digest: &str, directories: &'a [StepDirectory]) -> Self {
        EvalRunStepPublisher {
            trial,
            plan_digest: plan_digest.to_owned(),
            witnesses: std::cell::RefCell::new(Vec::new()),
            witness_rewards: std::cell::RefCell::new(Vec::new()),
            directories,
        }
    }

    /// Persists one step's verification witness beneath its held verify
    /// generation — the original pass's generation is the step's ordinal —
    /// returning the real durable reference the step's closure may name.
    /// The witness is complete on disk before this returns, so the closure
    /// request that follows never names unwritten evidence.
    pub(crate) fn publish_witness(
        &self,
        step: &StepKey,
        record: &crate::runs::trial::TrialRecord,
    ) -> Result<RunRelativePath, StepPublicationError> {
        // The step must name the held trial under this plan; the returned
        // reference always names the directory the bytes were written
        // beneath, never a descriptive path of foreign custody.
        if step.attempt != *self.trial.key() || step.plan_digest != self.plan_digest {
            return Err(StepPublicationError::NotDurable);
        }
        let reward = match &record.verification {
            VerifyRecord::Verified { metrics, .. } => Some(
                crate::model::wire::verifier::RewardDocument::new(metrics.clone())
                    .map_err(|_| StepPublicationError::NotDurable)?,
            ),
            _ => None,
        };
        let verify_name =
            crate::model::wire::verification_pass::generation_directory_name(step.ordinal);
        let verify = VerifyDirectory::create(self.trial, &verify_name)
            .map_err(|_| StepPublicationError::NotDurable)?;
        let capture = self
            .directories
            .get(step.ordinal as usize)
            .map(|directory| directory.capture_reference(step))
            .transpose()
            .map_err(|_| StepPublicationError::NotDurable)?
            .flatten();
        let witness = publish_verification_witness(&verify, step, step.ordinal, record, capture)?;
        let reference = witness.record.clone();
        self.witnesses.borrow_mut().push(witness);
        self.witness_rewards.borrow_mut().push(reward);
        Ok(reference)
    }
}

/// Publishes an original verifier under the already-reserved owning pass directory.
fn publish_verification_witness(
    verify: &VerifyDirectory,
    step: &StepKey,
    generation: u32,
    record: &crate::runs::trial::TrialRecord,
    capture: Option<crate::model::wire::step::result::StepCaptureReference>,
) -> Result<ProgramStepWitness, StepPublicationError> {
    // The verifier's evidence publishes beneath the held generation
    // descriptor, never through the trial pathname.
    #[cfg(unix)]
    crate::runs::trial::write_harbor_trial_artifacts_at(
        verify.custody(),
        verify.path(),
        record,
        crate::runs::trial::HarborArtifactLayout::VerificationGeneration,
    )
    .map_err(|_| StepPublicationError::NotDurable)?;
    #[cfg(not(unix))]
    crate::runs::trial::write_harbor_trial_artifacts(
        verify.path(),
        record,
        crate::runs::trial::HarborArtifactLayout::VerificationGeneration,
    )
    .map_err(|_| StepPublicationError::NotDurable)?;
    // The report is sealed when the verification produced one (the
    // trial-level rule); a reward-bearing outcome is never witnessed
    // without its sealed bytes — a seal failure is not durable.
    let report = match &record.verification {
        VerifyRecord::Verified { .. }
        | VerifyRecord::PatchTooLarge { .. }
        | VerifyRecord::PatchApplyFailed {} => {
            let payload = serde_json::to_vec(&record.verification)
                .map_err(|_| StepPublicationError::NotDurable)?;
            Some(seal_step_report(verify, &payload).ok_or(StepPublicationError::NotDurable)?)
        }
        VerifyRecord::NotRun {} | VerifyRecord::NoReward { .. } | VerifyRecord::Failed(_) => None,
    };
    #[cfg(unix)]
    let witness = crate::runs::trial::step_witness::write_at(
        verify.custody(),
        step,
        generation,
        record,
        report,
        capture,
    )?;
    #[cfg(not(unix))]
    let witness = crate::runs::trial::step_witness::write(
        verify.path(),
        step,
        generation,
        record,
        report,
        capture,
    )?;
    Ok(witness)
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    use super::*;
    use crate::model::wire::trial::identity::RepetitionKey;
    use crate::model::wire::trial::identity::TrialKey;
    use crate::runs::scheduler::trial_worker::TrialDirectory;
    use sha2::Digest as _;

    pub(super) struct RowsOnlySession(pub(super) Vec<Vec<u8>>);

    impl crate::runs::scheduler::trial_worker::SessionExecutionForProbe for RowsOnlySession {
        fn run<'a>(
            &'a mut self,
            _: std::rc::Rc<dyn aiperf_workloads::agent::api::tool::ToolDispatcher>,
            _: &'a aiperf_workloads::agent::cancel::SessionCancel,
        ) -> futures::future::LocalBoxFuture<'a, aiperf_core::model::agent::trajectory::AgentOutcome>
        {
            unreachable!("publication fixture is finish-only")
        }

        fn finish(self: Box<Self>) -> Vec<Vec<u8>> {
            self.0
        }
    }

    const PLAN: &str = "pppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppp";

    fn key(ordinal: u32) -> StepKey {
        StepKey {
            attempt: TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "p".to_owned(),
                    task_id: "t".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
            plan_digest: PLAN.to_owned(),
            ordinal,
        }
    }

    fn trial_directory(root: &std::path::Path) -> TrialDirectory {
        let trial_key = key(0).attempt;
        std::fs::create_dir_all(root.join(trial_key.directory().as_str())).unwrap();
        let run = aiperf_core::fsio::artifact_file::open_run_directory(root).unwrap();
        TrialDirectory::hold_for_test(&trial_key, root, &run)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn original_step_rows_and_capture_survive_label_replacement() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (clock, worker) = codec_tests::worker();
                let svc = worker.services(&clock);

                let root = tempfile::tempdir().unwrap();
                let trial = trial_directory(root.path());
                let directories = vec![StepDirectory::create(&trial, 0).unwrap()];
                let label = &directories[0].path;
                let original = trial.path().join("original-step");
                std::fs::rename(label, &original).unwrap();
                std::fs::create_dir(label).unwrap();
                write_step_rows(&directories[0], &[b"{}".to_vec()]).unwrap();
                let record =
                    crate::runs::trial::TrialRecord::failed(TrialStage::Verify, "synthetic");
                let seal = EvalRunStepFreeze::new(&trial, PLAN, &directories, &svc, None)
                    .freeze_step_artifacts(&key(0), &record)
                    .await
                    .unwrap();
                assert!(
                    crate::runs::trial::reload_raw_artifacts_at(
                        &directories[0].clone_custody().unwrap(),
                        &seal.artifacts
                    )
                    .is_ok()
                );
                assert_eq!(
                    std::fs::read(original.join("records.jsonl")).unwrap(),
                    b"{}\n"
                );
                assert!(!label.join("records.jsonl").exists());

                worker.close().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn session_publication_preserves_optional_raw_fault() {
        let root = tempfile::tempdir().unwrap();
        let trial = trial_directory(root.path());
        let directory = StepDirectory::create(&trial, 0).unwrap();
        let session = Session::Injected(Box::new(RowsOnlySession(vec![
            b"{\"observed\":true}".to_vec(),
        ])));
        let finished = session.finish(true).await.unwrap();
        directory
            .write(crate::capture::raw_capture::RAW_RECORDS_FILE, b"existing")
            .unwrap();
        let original =
            crate::runs::trial::TrialRecord::failed(TrialStage::Agent, "original fixture failure");
        let reference = publish_session(&directory, &key(0), &finished, &original).unwrap();
        assert_eq!(reference, key(0).session_record_path().unwrap());
        let document: StepSessionDocument = serde_json::from_slice(
            &std::fs::read(directory.path.join(StepKey::SESSION_RECORD_FILE)).unwrap(),
        )
        .unwrap();
        assert_eq!(document.verification.as_ref(), Some(&original.verification));
        assert_eq!(document.agent_failure, original.agent_failure);
        assert_eq!(document.reference_solution, original.reference_solution);
        assert!(document.agent.is_none());
        assert!(document.token_source.is_none());
        let capture = document.client_capture.unwrap();
        assert!(capture.raw.digest.is_none());
        assert!(capture.reconciliation.is_none());
        assert_eq!(
            std::fs::read(directory.path.join("records.jsonl")).unwrap(),
            b"{\"observed\":true}\n"
        );
        assert_eq!(
            std::fs::read(directory.path.join("raw.jsonl")).unwrap(),
            b"existing"
        );
    }

    #[test]
    fn final_settlement_is_append_only_and_preserves_later_cleanup_uncertainty() {
        let root = tempfile::tempdir().unwrap();
        let trial = trial_directory(root.path());
        let directory = StepDirectory::create(&trial, 0).unwrap();
        let publisher = EvalRunStepPublisher::new(&trial, PLAN, &[]);
        let mut record =
            crate::runs::trial::TrialRecord::failed(TrialStage::Verify, "test failure");
        let reference = publisher.publish_witness(&key(0), &record).unwrap();
        let original = std::fs::read(root.path().join(reference.as_str())).unwrap();
        record
            .teardown_errors
            .push("original cleanup remains uncertain".to_owned());
        publish_step_record(&directory, &key(0), &record, true).unwrap();
        assert_eq!(
            std::fs::read(root.path().join(reference.as_str())).unwrap(),
            original
        );
        let final_record: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path.join(STEP_SETTLEMENT_FILE)).unwrap(),
        )
        .unwrap();
        assert_eq!(final_record["schema"], "aiperf.eval.step-settlement/1");
        assert_eq!(final_record["step"], serde_json::to_value(key(0)).unwrap());
        assert_eq!(
            final_record["teardown_errors"],
            serde_json::json!(["original cleanup remains uncertain"])
        );
        assert!(final_record["agent"].is_null());
        assert!(final_record["agent_failure"].is_null());
        assert!(publish_step_record(&directory, &key(0), &record, true).is_err());
    }

    #[test]
    fn secondary_stage_failures_persist_without_inventing_cleanup_and_old_witnesses_stay_absent() {
        let root = tempfile::tempdir().unwrap();
        let trial = trial_directory(root.path());
        let directory = StepDirectory::create(&trial, 0).unwrap();
        let publisher = EvalRunStepPublisher::new(&trial, PLAN, &[]);
        let mut record =
            crate::runs::trial::TrialRecord::failed(TrialStage::Freeze, "original capture failure");
        record.secondary_stage_failures.push(StageFailure {
            stage: TrialStage::Agent,
            reason: "actual later session publication failure".to_owned(),
            admission: None,
        });
        let reference = publisher.publish_witness(&key(0), &record).unwrap();
        let mut witness: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.path().join(reference.as_str())).unwrap())
                .unwrap();
        assert_eq!(
            witness["secondary_stage_failures"][0]["reason"],
            "actual later session publication failure"
        );
        assert_eq!(witness["teardown_errors"], serde_json::json!([]));
        witness
            .as_object_mut()
            .unwrap()
            .remove("secondary_stage_failures");
        let without_failures: StepVerificationWitness = serde_json::from_value(witness).unwrap();
        assert!(without_failures.secondary_stage_failures.is_none());
        publish_step_record(&directory, &key(0), &record, true).unwrap();
        let settlement: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path.join(STEP_SETTLEMENT_FILE)).unwrap(),
        )
        .unwrap();
        assert_eq!(
            settlement["secondary_stage_failures"][0]["reason"],
            "actual later session publication failure"
        );
        assert_eq!(settlement["teardown_errors"], serde_json::json!([]));
        assert_eq!(
            settlement["verification"],
            serde_json::to_value(&record.verification).unwrap()
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn shared_codec_is_the_only_original_program_delta_writer() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (clock, worker) = codec_tests::worker();
                let svc = worker.services(&clock);

                let root = tempfile::tempdir().unwrap();
                let trial = trial_directory(root.path());
                let directories = vec![StepDirectory::create(&trial, 0).unwrap()];
                let freeze = EvalRunStepFreeze::new(&trial, PLAN, &directories, &svc, None);
                let mut record =
                    crate::runs::trial::TrialRecord::failed(TrialStage::Freeze, "fixture");
                let bytes = b"original Di\n".to_vec();
                record.patch = Some(crate::runs::trial::FrozenPatch {
                    sha256: format!("{:x}", sha2::Sha256::digest(&bytes)),
                    bytes: bytes.clone(),
                    base_tree: "1".repeat(40),
                });
                let seal = freeze
                    .freeze_step_artifacts(&key(0), &record)
                    .await
                    .unwrap();
                assert!(seal.fresh_replay.is_none());
                assert_eq!(
                    std::fs::read(directories[0].path.join("patch.diff")).unwrap(),
                    bytes
                );
                assert!(directories[0].path.join("frozen-inputs.json").is_file());
                assert!(
                    freeze
                        .freeze_step_artifacts(&key(0), &record)
                        .await
                        .is_err()
                );
                assert_eq!(
                    std::fs::read(directories[0].path.join("patch.diff")).unwrap(),
                    bytes
                );

                worker.close().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn program_frozen_patch_without_qualified_data_never_publishes_artifact_only_seal() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (clock, worker) = codec_tests::worker();
                let svc = worker.services(&clock);

                let root = tempfile::tempdir().unwrap();
                let trial = trial_directory(root.path());
                let directories = vec![StepDirectory::create(&trial, 0).unwrap()];
                let freeze = EvalRunStepFreeze::new(&trial, PLAN, &directories, &svc, None);
                let mut record =
                    crate::runs::trial::TrialRecord::failed(TrialStage::Freeze, "fixture");
                record.verification_authority =
                    Some(crate::model::core::verification::VerificationAuthority::FrozenPatch);
                assert!(record.fresh_replay.is_none());
                assert!(
                    freeze
                        .freeze_step_artifacts(&key(0), &record)
                        .await
                        .is_err()
                );
                assert!(!directories[0].path.join("frozen-inputs.json").exists());
                assert!(!directories[0].path.join("patch.diff").exists());

                worker.close().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn original_cancel_prevents_frozen_metadata_or_step_seal_publication() {
        tokio::task::LocalSet::new()
            .run_until(async {
                use aiperf_core::model::agent::cancel::CancelSource;
                use aiperf_workloads::agent::api::cancel::CancelLatch;
                let (clock, worker) = codec_tests::worker();
                let svc = worker.services(&clock);
                let root = tempfile::tempdir().unwrap();
                let trial = trial_directory(root.path());
                let directories = vec![StepDirectory::create(&trial, 0).unwrap()];
                let latch = CancelLatch::new();
                latch.fire(CancelSource::Parent);
                let freeze = EvalRunStepFreeze::new(&trial, PLAN, &directories, &svc, Some(&latch));
                let record = crate::runs::trial::TrialRecord::failed(TrialStage::Freeze, "fixture");
                assert!(
                    freeze
                        .freeze_step_artifacts(&key(0), &record)
                        .await
                        .is_err()
                );
                assert!(
                    std::fs::read_dir(&directories[0].path)
                        .unwrap()
                        .next()
                        .is_none()
                );
                worker.close().await;
                assert_eq!(latch.source(), Some(CancelSource::Parent));
            })
            .await;
    }

    /// A frozen capture persists beneath its per-step directory under held
    /// custody, and its seal reloads the same bytes.
    #[tokio::test(flavor = "current_thread")]
    async fn freeze_persists_each_step_capture_beneath_held_custody() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (clock, worker) = codec_tests::worker();
                let svc = worker.services(&clock);

                let root = tempfile::tempdir().unwrap();
                let trial = trial_directory(root.path());
                let directories = vec![
                    StepDirectory::create(&trial, 0).unwrap(),
                    StepDirectory::create(&trial, 1).unwrap(),
                ];
                let freeze = EvalRunStepFreeze::new(&trial, PLAN, &directories, &svc, None);
                let mut record = crate::runs::trial::TrialRecord::failed(
                    crate::model::wire::trial::stage::TrialStage::Verify,
                    "synthetic",
                );
                record.image_id = Some("original-first-image".to_owned());
                record.effective_workdir = Some("/original-first".to_owned());
                let first = freeze
                    .freeze_step_artifacts(&key(0), &record)
                    .await
                    .unwrap();
                record.image_id = Some("original-second-image".to_owned());
                record.effective_workdir = Some("/original-second".to_owned());
                let second = freeze
                    .freeze_step_artifacts(&key(1), &record)
                    .await
                    .unwrap();
                for (ordinal, image, workdir) in [
                    (0, "original-first-image", "/original-first"),
                    (1, "original-second-image", "/original-second"),
                ] {
                    let bytes = std::fs::read(directories[ordinal].path.join("frozen-inputs.json"))
                        .unwrap();
                    let retained: frozen_inputs::FrozenStepInputs =
                        serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(retained.step, key(ordinal as u32));
                    assert_eq!(retained.inputs.image_id.as_deref(), Some(image));
                    assert_eq!(retained.inputs.effective_workdir.as_deref(), Some(workdir));
                    assert_eq!(retained.seal().as_ref(), Some(&first));
                }
                // A genuine empty capture seals identically for every step (the seal
                // carries content identities, never a path or step identity); the
                // per-step DIRECTORIES are the distinct custody.
                assert_eq!(first, second);
                let relative = key(0).attempt.directory();
                let step_dir = root
                    .path()
                    .join(relative.as_str())
                    .join(step_capture_directory_name(0));
                assert!(
                    root.path()
                        .join(relative.as_str())
                        .join(step_capture_directory_name(1))
                        .is_dir(),
                    "each step's capture has its own directory"
                );
                let held =
                    aiperf_core::fsio::artifact_file::open_directory_no_follow(&step_dir).unwrap();
                let reloaded =
                    crate::runs::trial::reload_raw_artifacts_at(&held, &first.artifacts).unwrap();
                assert!(reloaded.is_empty(), "the genuine empty capture round-trips");
                // A step naming another trial or plan is rejected before any
                // write (ordinal 2 has no legitimate capture yet, so its absence
                // proves the rejection preceded any effect).
                let mut foreign = key(2);
                foreign.attempt.trial_index = 9;
                assert!(
                    freeze
                        .freeze_step_artifacts(&foreign, &record)
                        .await
                        .is_err()
                );
                let mut wrong_plan = key(2);
                wrong_plan.plan_digest = "other".to_owned();
                assert!(
                    freeze
                        .freeze_step_artifacts(&wrong_plan, &record)
                        .await
                        .is_err()
                );
                assert!(
                    !root
                        .path()
                        .join(relative.as_str())
                        .join(step_capture_directory_name(2))
                        .exists(),
                    "no directory was created for a foreign step"
                );

                worker.close().await;
            })
            .await;
    }

    /// A step's witness is complete beneath its verify generation before
    /// publication returns, at exactly the canonical closure record path.
    #[test]
    fn publish_witness_writes_the_canonical_record_beneath_held_custody() {
        let root = tempfile::tempdir().unwrap();
        let trial = trial_directory(root.path());
        let publisher = EvalRunStepPublisher::new(&trial, PLAN, &[]);
        let record = crate::runs::trial::TrialRecord::failed(
            crate::model::wire::trial::stage::TrialStage::Verify,
            "synthetic",
        );
        let reference = publisher.publish_witness(&key(0), &record).unwrap();
        assert_eq!(
            reference.as_str(),
            "trials/p/t/rep-0/trial-0/verify-0/verification.json"
        );
        let witness = std::fs::read(root.path().join(reference.as_str())).unwrap();
        use sha2::{Digest, Sha256};
        assert_eq!(
            publisher.witnesses.borrow()[0].sha256,
            format!("{:x}", Sha256::digest(&witness))
        );
        let parsed: serde_json::Value = serde_json::from_slice(&witness).unwrap();
        assert_eq!(parsed["schema"], WITNESS_SCHEMA);
        assert_eq!(parsed["generation"], 0);
        // A failed verification seals no report blob, and the witness keeps
        // the failure terminal rather than dropping it.
        assert!(parsed["report"].is_null());
        assert_eq!(parsed["verification"]["kind"], "failed");
        // A step naming another trial is rejected before any write (an
        // unused ordinal, so no directory collision could mask the guard).
        let mut foreign = key(1);
        foreign.attempt.trial_index = 9;
        assert!(publisher.publish_witness(&foreign, &record).is_err());
        assert!(
            !root
                .path()
                .join(key(0).attempt.directory().as_str())
                .join("verify-1")
                .exists(),
            "no generation directory was created for a foreign step"
        );
    }
}

// ===== Suite worker driving wiring: the composition's drive factory =====

use std::collections::VecDeque;
use std::rc::Rc;

use crate::execution::task::harbor::BoundHarborTask;
use crate::model::wire::plan::BenchmarkStepPlan;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::StageFailure;
use crate::model::wire::trial::stage::TrialStage;

use super::trial_worker::{HarborWorker, Session, TrialWorkerError};
use super::worker::{TrialReport, WorkerEvents};

/// One step's durable retained-record publication beneath its step
/// directory: the completed step's agent stop, verification terminal and
/// teardown facts. Descriptive evidence only — the journaled closure is the
/// lineage authority.
#[derive(Debug, serde::Serialize)]
struct StepRecordPublication<'a> {
    schema: &'static str,
    ordinal: usize,
    step: &'a StepKey,
    stop: Option<&'a aiperf_core::model::agent::stop::AgentStopReason>,
    agent: Option<crate::model::wire::trial::record::agent::AgentOutcomeDocument>,
    agent_failure: Option<&'a crate::model::wire::trial::record::OrdinaryAgentFailure>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_solution:
        Option<&'a crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord>,
    verification: &'a VerifyRecord,
    secondary_stage_failures: &'a [StageFailure],
    teardown_errors: &'a [String],
}

/// The per-step retained-record publication leaf beneath the step's
/// directory.
const STEP_RECORD_FILE: &str = "record.json";

/// The original owner's post-close observation, separate from the immutable
/// pre-close verifier witness. Presence is descriptive, never live-state custody.
const STEP_SETTLEMENT_FILE: &str = "settlement.json";

fn publish_step_record(
    directory: &StepDirectory,
    step: &StepKey,
    record: &crate::runs::trial::TrialRecord,
    is_settlement: bool,
) -> Result<(), String> {
    let payload = serde_json::to_vec_pretty(&StepRecordPublication {
        schema: if is_settlement {
            "aiperf.eval.step-settlement/1"
        } else {
            "aiperf.eval.step-record/1"
        },
        ordinal: step.ordinal as usize,
        step,
        stop: record.agent.as_ref().map(|outcome| &outcome.stop),
        agent: record
            .agent
            .as_ref()
            .map(crate::model::wire::trial::record::agent::AgentOutcomeDocument::from_outcome),
        agent_failure: record.agent_failure.as_ref(),
        reference_solution: record.reference_solution.as_ref(),
        verification: &record.verification,
        secondary_stage_failures: &record.secondary_stage_failures,
        teardown_errors: &record.teardown_errors,
    })
    .map_err(|error| format!("serializing the original step record: {error}"))?;
    directory.write(
        if is_settlement {
            STEP_SETTLEMENT_FILE
        } else {
            STEP_RECORD_FILE
        },
        &payload,
    )
}

/// Original session/terminal observations before freeze and verifier admission.
/// These grant no grading or cleanup authority. Opaque external decisions retain absent native fields.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StepSessionDocument {
    schema: String,
    step: StepKey,
    agent: Option<crate::model::wire::trial::record::agent::AgentOutcomeDocument>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    verification: Option<VerifyRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    agent_failure: Option<crate::model::wire::trial::record::OrdinaryAgentFailure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reference_solution:
        Option<crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord>,
    token_source: Option<String>,
    client_capture: Option<crate::capture::raw_capture::ClientCaptureLabel>,
    external_agent: Option<super::trial_worker::ExternalAgentDocument>,
    session_retire_errors: u64,
}

fn publish_session(
    directory: &StepDirectory,
    step: &StepKey,
    finished: &super::trial_worker::FinishedSession,
    record: &crate::runs::trial::TrialRecord,
) -> Result<RunRelativePath, String> {
    write_step_rows(directory, &finished.rows)?;
    let external_agent = finished
        .external
        .as_ref()
        .map(|terminal| {
            let output = if terminal.output.is_empty() {
                "empty".to_owned()
            } else {
                directory.write_agent_output(&terminal.output)?;
                "agent/stdout.txt".to_owned()
            };
            Ok::<_, String>(super::trial_worker::ExternalAgentDocument {
                termination: terminal.termination,
                output_bytes: terminal.output_bytes,
                output,
            })
        })
        .transpose()?;
    let client_capture = finished.raw_rows.as_ref().map(|raw| {
        use crate::capture::raw_capture::{ClientCaptureLabel, RawArtifactLabel, SerializedRawCapture};
        let label = match raw {
            SerializedRawCapture::Rows(rows, skipped) => {
                match directory.write(crate::capture::raw_capture::RAW_RECORDS_FILE, &step_rows_payload(rows)) {
                    Ok(()) => RawArtifactLabel::published_rows(
                        crate::capture::raw_capture::raw_rows_digest(rows), rows, *skipped,
                    ),
                    Err(reason) => {
                        tracing::warn!(attempt = %step.attempt, ordinal = step.ordinal, %reason, "optional raw step capture publication failed; score kept");
                        RawArtifactLabel::write_failed()
                    }
                }
            }
            SerializedRawCapture::Faulted(error) => {
                tracing::warn!(attempt = %step.attempt, ordinal = step.ordinal, %error, "optional raw step capture serialization failed; score kept");
                RawArtifactLabel::write_failed()
            }
        };
        ClientCaptureLabel::from_raw(label)
    });
    let document = StepSessionDocument {
        schema: "aiperf.eval.step-session/1".to_owned(),
        step: step.clone(),
        agent: finished
            .token_source
            .as_ref()
            .and(record.agent.as_ref())
            .map(crate::model::wire::trial::record::agent::AgentOutcomeDocument::from_outcome),
        verification: Some(record.verification.clone()),
        agent_failure: record.agent_failure.clone(),
        reference_solution: record.reference_solution,
        token_source: finished.token_source.clone(),
        client_capture,
        external_agent,
        session_retire_errors: finished.session_retire_errors,
    };
    let payload = serde_json::to_vec_pretty(&document).map_err(|error| error.to_string())?;
    directory.write(StepKey::SESSION_RECORD_FILE, &payload)?;
    step.session_record_path()
}

/// The suite's per-step drive factory borrows the actual ordinal-ordered
/// ingress preparations. The lifecycle owns clones of those prepared facts
/// and preflights the original source/member/plan chain independently.
pub(crate) struct EvalRunStepDriveFactory<'a> {
    worker: &'a HarborWorker,
    key: &'a TrialKey,
    /// Index original immutable plan entries once; authored labels are not identities.
    ordinals: std::collections::BTreeMap<*const BenchmarkStepPlan, usize>,
    plans: Vec<crate::runs::trial::TrialPlan>,
    /// Original ingress-prepared facts in authored order; the driver owns
    /// clones of these facts, never a second materialization or resolution.
    bindings: &'a [BoundHarborTask],
    directories: &'a [StepDirectory],
    allowance_clock: Rc<dyn aiperf_core::clock::Clock>,
    raw_capture: bool,
    initial: std::cell::RefCell<Option<Session>>,
    /// Session retirement faults accumulated across steps (each step's
    /// session finalization adds its own).
    retire_errors: Rc<std::cell::Cell<u64>>,
    events: &'a WorkerEvents,
}

impl EvalRunStepDriveFactory<'_> {
    async fn publish_session(
        &self,
        ordinal: usize,
        finished: &super::trial_worker::FinishedSession,
        original: &crate::runs::trial::TrialRecord,
    ) -> Result<(), String> {
        self.retire_errors
            .set(self.retire_errors.get() + finished.session_retire_errors);
        let step = StepKey {
            attempt: self.key.clone(),
            plan_digest: self.worker.ctx.plan_digest.clone(),
            ordinal: ordinal as u32,
        };
        let record = publish_session(&self.directories[ordinal], &step, finished, original)?;
        self.events
            .step_agent_recorded(step, record)
            .await
            .map_err(|error| error.to_string())
    }

    /// The step's ordinal in the plan's authored order (the driver passes
    /// the plan's own step entries).
    fn ordinal(&self, step: &BenchmarkStepPlan) -> usize {
        // execute_step_program lends entries from this exact retained plan.
        // The index borrows their addresses only; it never dereferences a raw pointer.
        self.ordinals[&std::ptr::from_ref(step)]
    }
}

impl crate::runs::trial::StepDriveFactory for EvalRunStepDriveFactory<'_> {
    type Agent = Session;

    fn step_plan(&mut self, step: &BenchmarkStepPlan) -> crate::runs::trial::TrialPlan {
        self.plans[self.ordinal(step)]
    }

    fn verification_selection(
        &mut self,
        _step: &BenchmarkStepPlan,
    ) -> crate::runs::trial::StepVerificationSelection {
        #[cfg(test)]
        if self.ordinal(_step) + 1 == self.plans.len()
            && self.worker.ctx.disable_final_program_verification.as_ref() == Some(self.key)
        {
            return crate::runs::trial::StepVerificationSelection::Disabled;
        }
        // A missing separate verifier selects Shared, not disabled verification.
        crate::runs::trial::StepVerificationSelection::Enabled
    }

    fn step_custody(&mut self, step: &BenchmarkStepPlan) -> Result<std::fs::File, StageFailure> {
        let result = self.directories[self.ordinal(step)].clone_custody();
        result.map_err(|error| StageFailure {
            stage: TrialStage::Freeze,
            reason: format!("opening original step capture custody: {error}"),
            admission: None,
        })
    }

    async fn capture_quiesced(
        &mut self,
        step: &BenchmarkStepPlan,
        agent: Option<&mut Self::Agent>,
        quiesced: crate::runs::trial::QuiescedAgentCapture<'_>,
    ) -> Result<(), StageFailure> {
        let ordinal = self.ordinal(step);
        let session = agent.or_else(|| self.initial.get_mut().as_mut());
        let native = match session {
            Some(session) => {
                session
                    .capture_quiesced(&quiesced, self.directories[ordinal].custody())
                    .await
            }
            None => Err(StageFailure {
                stage: TrialStage::Freeze,
                reason: "original initial session capture owner unavailable".to_owned(),
                admission: None,
            }),
        };
        super::trial_worker::capture_boundaries(native, async {
            #[cfg(unix)]
            {
                let observation = capture::QuiescedCaptureObservation {
                    schema: "aiperf.eval.quiesced-capture-observation/2".to_owned(),
                    step: StepKey {
                        attempt: self.key.clone(),
                        plan_digest: self.worker.ctx.plan_digest.clone(),
                        ordinal: ordinal as u32,
                    },
                    observer_ordinal: ordinal as u32,
                    original_task_id: quiesced.identity().task_id.clone(),
                    original_task_generation: quiesced.identity().generation.clone(),
                    agent_outcome_observed: quiesced.record().agent.is_some(),
                    ordinary_agent_failure: quiesced.record().agent_failure.clone(),
                    request_attribution: "unestablished".to_owned(),
                };
                self.directories[ordinal]
                    .publish_quiesced_capture(observation)
                    .map_err(|reason| StageFailure {
                        stage: TrialStage::Freeze,
                        reason,
                        admission: None,
                    })?;
            }
            #[cfg(not(unix))]
            let _ = (ordinal, quiesced);
            Ok(())
        })
        .await
    }

    async fn run_initial(
        &mut self,
        step: &BenchmarkStepPlan,
        dispatcher: Rc<dyn aiperf_workloads::agent::api::tool::ToolDispatcher>,
        wall_ns: Option<u64>,
        native_deadline: Option<aiperf_core::clock::ClockDeadline>,
        prepared_instruction: Option<String>,
        _terminal: Option<crate::execution::task_runtime::PreparedExternalDriverCommand>,
        runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> crate::runs::trial::AgentPhaseOutcome {
        let ordinal = self.ordinal(step);
        // The initial step's private directory was created before its session opened.
        let step_dir = self.directories[ordinal].path.clone();
        #[expect(
            clippy::expect_used,
            reason = "invariant: the initial step retains its original session until retirement"
        )]
        let session = self
            .initial
            .get_mut()
            .as_mut()
            .expect("the initial step retains its original session until retirement");
        self.events.environment_opened(self.key).await;
        self.worker.stage(self.key, TrialStage::Agent);
        let outcome = session
            .run(
                self.allowance_clock.clone(),
                dispatcher,
                wall_ns,
                native_deadline,
                prepared_instruction,
                &step_dir,
                aiperf_workloads::agent::cancel::SessionCancel::eval(),
                None,
                runtime,
            )
            .await;
        if outcome
            .as_ref()
            .is_ok_and(|outcome| outcome.stop.needs_verification())
        {
            self.worker.stage(self.key, TrialStage::Freeze);
        }
        session.agent_phase(outcome)
    }

    async fn finish_initial(
        &mut self,
        step: &BenchmarkStepPlan,
        stage: &mut crate::runs::trial::AgentStage,
    ) -> Result<(), StageFailure> {
        let session = self.initial.get_mut().take().ok_or_else(|| StageFailure {
            stage: TrialStage::Agent,
            reason: "original initial session retirement owner unavailable".to_owned(),
            admission: None,
        })?;
        self.finish_agent(step, session, stage).await
    }

    async fn publish_completed(
        &mut self,
        _step: &BenchmarkStepPlan,
        record: &crate::runs::trial::TrialRecord,
        original: &crate::execution::task::harbor::OriginalHarborStep,
        _identity: &crate::model::wire::task::runtime::OwnedTaskIdentity,
    ) -> Result<(), StageFailure> {
        // The completed predecessor's retained record persists beneath its
        // step directory (created at that step's session start) before the
        // successor's effects begin.
        let step = StepKey {
            attempt: self.key.clone(),
            plan_digest: self.worker.ctx.plan_digest.clone(),
            ordinal: original.ordinal() as u32,
        };
        publish_step_record(&self.directories[original.ordinal()], &step, record, false).map_err(
            |reason| StageFailure {
                stage: TrialStage::Verify,
                reason,
                admission: None,
            },
        )?;
        Ok(())
    }

    async fn prepare_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        scope: aiperf_core::model::exchange::redact::PersistenceSecrets,
    ) -> Result<
        (
            Session,
            Option<crate::runs::trial::ProviderEnvironmentOverride>,
            aiperf_workloads::agent::api::cancel::CancelLatch,
            Option<crate::runs::trial::ExternalDriverRequest>,
        ),
        StageFailure,
    > {
        let ordinal = self.ordinal(step);
        let session = self
            .worker
            .open_session(
                self.key,
                &self.bindings[ordinal],
                self.plans[ordinal].agent_budget,
                self.raw_capture,
                self.directories[ordinal].custody(),
                Some(scope),
                self.plans.len(),
                ordinal,
            )
            .await
            .map_err(|reason| StageFailure {
                stage: TrialStage::Provision,
                reason,
                admission: None,
            })?;
        let provider = session.provider_environment_override().cloned();
        Ok((
            session,
            provider,
            aiperf_workloads::agent::api::cancel::CancelLatch::new(),
            None,
        ))
    }

    async fn run_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        agent: &mut Session,
        dispatcher: Rc<dyn aiperf_workloads::agent::api::tool::ToolDispatcher>,
        wall_ns: Option<u64>,
        native_deadline: Option<aiperf_core::clock::ClockDeadline>,
        prepared_instruction: Option<String>,
        _terminal: Option<crate::execution::task_runtime::PreparedExternalDriverCommand>,
        runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> crate::runs::trial::AgentPhaseOutcome {
        let ordinal = self.ordinal(step);
        let step_dir = &self.directories[ordinal].path;
        self.worker.stage(self.key, TrialStage::Agent);
        let outcome = agent
            .run(
                self.allowance_clock.clone(),
                dispatcher,
                wall_ns,
                native_deadline,
                prepared_instruction,
                step_dir,
                aiperf_workloads::agent::cancel::SessionCancel::eval(),
                None,
                runtime,
            )
            .await;
        if outcome
            .as_ref()
            .is_ok_and(|outcome| outcome.stop.needs_verification())
        {
            self.worker.stage(self.key, TrialStage::Freeze);
        }
        agent.agent_phase(outcome)
    }

    async fn finish_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        agent: Session,
        stage: &mut crate::runs::trial::AgentStage,
    ) -> Result<(), StageFailure> {
        let ordinal = self.ordinal(step);
        // The step's session finalizes beneath its own directory; a
        // finalization failure is the step's hard stop, never silently
        // dropped diagnostics.
        let finished = agent
            .finish(self.raw_capture)
            .await
            .map_err(|reason| StageFailure {
                stage: TrialStage::Agent,
                reason,
                admission: None,
            })?;
        let record = match &*stage {
            crate::runs::trial::AgentStage::Terminal(record) => record.as_ref(),
            crate::runs::trial::AgentStage::Frozen(frozen) => frozen.record(),
        };
        self.publish_session(ordinal, &finished, record)
            .await
            .map_err(|reason| StageFailure {
                stage: TrialStage::Agent,
                reason,
                admission: None,
            })?;
        Ok(())
    }

    async fn prepare_verification(
        &mut self,
        _step: &BenchmarkStepPlan,
        _selection: crate::runs::trial::StepVerificationSelection,
        _record: &crate::runs::trial::TrialRecord,
    ) -> Result<(), StageFailure> {
        Ok(())
    }

    async fn agent_closed(
        &mut self,
        _step: &BenchmarkStepPlan,
        _closed: crate::runs::trial::ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), crate::runs::trial::FreshVerifyPublicationError> {
        #[cfg(test)]
        if self.ordinal(_step) + 1 == self.plans.len()
            && self.worker.ctx.cancel_final_program_publication.as_ref() == Some(self.key)
        {
            // This callback is lent only after the real original Agent close.
            // Persist its actual record before firing the same live worker latch.
            let bytes = serde_json::to_vec(&_closed.record().verification)
                .map_err(|_| crate::runs::trial::FreshVerifyPublicationError)?;
            self.directories[self.ordinal(_step)]
                .write("test-final-agent-closed.json", &bytes)
                .map_err(|_| crate::runs::trial::FreshVerifyPublicationError)?;
            self.events
                .cancellation()
                .fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
        }
        // The ordinary suite path publishes no terminal closed-Agent
        // checkpoint (that is the terminal driver's lane); the frozen
        // handoff rides the lifecycle's own custody.
        Ok(())
    }
}

/// Original per-step output custody, allocated before any session effects.
struct StepDirectory {
    path: std::path::PathBuf,
    #[cfg(unix)]
    custody: std::fs::File,
    #[cfg(unix)]
    capture: std::cell::RefCell<Option<capture::HeldStepCapture>>,
}

impl StepDirectory {
    fn create(trial: &TrialDirectory, ordinal: usize) -> Result<Self, String> {
        let name = step_capture_directory_name(ordinal as u32);
        let path = trial.path().join(&name);
        #[cfg(unix)]
        let custody =
            aiperf_core::fsio::artifact_file::create_private_directory_at(trial.custody(), &name)
                .map_err(|error| format!("creating {name}: {error}"))?;
        #[cfg(not(unix))]
        std::fs::create_dir(&path).map_err(|error| format!("creating {name}: {error}"))?;
        Ok(Self {
            path,
            #[cfg(unix)]
            custody,
            #[cfg(unix)]
            capture: std::cell::RefCell::new(None),
        })
    }

    fn custody(&self) -> Option<&std::fs::File> {
        #[cfg(unix)]
        {
            Some(&self.custody)
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    fn clone_custody(&self) -> std::io::Result<std::fs::File> {
        #[cfg(unix)]
        {
            self.custody.try_clone()
        }
        #[cfg(not(unix))]
        {
            Err(std::io::ErrorKind::Unsupported.into())
        }
    }

    fn write_agent_output(&self, payload: &[u8]) -> Result<(), String> {
        #[cfg(unix)]
        {
            let directory = aiperf_core::fsio::artifact_file::create_private_directory_at(
                &self.custody,
                "agent",
            )
            .map_err(|error| error.to_string())?;
            aiperf_core::fsio::artifact_file::write_create_new_at(
                &directory,
                "stdout.txt",
                payload,
            )
            .map_err(|error| error.to_string())?;
            directory
                .sync_all()
                .and_then(|()| self.custody.sync_all())
                .map_err(|error| error.to_string())
        }
        #[cfg(not(unix))]
        {
            let directory = self.path.join("agent");
            std::fs::create_dir(&directory).map_err(|error| error.to_string())?;
            aiperf_core::fsio::artifact_file::write_create_new(
                &directory.join("stdout.txt"),
                payload,
            )
            .map_err(|error| error.to_string())
        }
    }

    fn write(&self, name: &str, payload: &[u8]) -> Result<(), String> {
        #[cfg(unix)]
        {
            aiperf_core::fsio::artifact_file::write_create_new_at(&self.custody, name, payload)
                .map_err(|error| format!("writing step {name}: {error}"))?;
            self.custody
                .sync_all()
                .map_err(|error| format!("syncing step {name}: {error}"))?;
        }
        #[cfg(not(unix))]
        aiperf_core::fsio::artifact_file::write_create_new(&self.path.join(name), payload)
            .map_err(|error| format!("writing step {name}: {error}"))?;
        Ok(())
    }
}

/// Persists required request rows under the step's own original trial custody.
fn write_step_rows(directory: &StepDirectory, rows: &[Vec<u8>]) -> Result<(), String> {
    directory.write("records.jsonl", &step_rows_payload(rows))
}

fn step_rows_payload(rows: &[Vec<u8>]) -> Vec<u8> {
    let mut payload = Vec::new();
    for row in rows {
        payload.extend_from_slice(row);
        payload.push(b'\n');
    }
    payload
}

/// The thin composition-facing freeze port over the real held-custody
/// mechanics.
#[async_trait::async_trait(?Send)]
impl crate::runs::trial::StepArtifactFreeze for EvalRunStepFreeze<'_, '_> {
    async fn freeze_step_artifacts(
        &mut self,
        step: &StepKey,
        record: &crate::runs::trial::TrialRecord,
    ) -> Result<StepInputSeal, crate::model::wire::execution_error::EvalExecutionError> {
        EvalRunStepFreeze::freeze_step_artifacts(self, step, record).await
    }
}

/// The thin composition-facing witness publisher port over the real
/// held-custody mechanics.
#[async_trait::async_trait(?Send)]
impl crate::runs::trial::StepVerificationPublisher for EvalRunStepPublisher<'_> {
    async fn publish_witness(
        &mut self,
        step: &StepKey,
        record: &crate::runs::trial::TrialRecord,
    ) -> Result<RunRelativePath, StepPublicationError> {
        EvalRunStepPublisher::publish_witness(self, step, record)
    }
}

/// Drives one multi-step trial's authored program: per-step freeze, seal,
/// verification, witness and durable closure, then the trial's terminal
/// publication from the settled final record. Every per-step publication is
/// real (held-custody writes) before the lineage-gated durable ack.
pub(crate) async fn run(
    worker: &HarborWorker,
    key: &TrialKey,
    task: &BoundHarborTask,
    trial: &TrialDirectory,
    relative: &RunRelativePath,
    events: &WorkerEvents,
) -> Result<Option<TrialReport>, TrialWorkerError> {
    let imported = task
        .imported()
        .ok_or("a multi-step program requires the original import")?;
    let live_plan = imported
        .package
        .live_execution_plan()
        .map_err(|error| error.to_string())?;
    let plan = &live_plan;
    let steps = plan.steps().len();
    let factory_bindings = match task.prepared_program() {
        Some(program) => program.bindings(),
        None if plan.has_explicit_steps && steps == 1 => std::slice::from_ref(task),
        None => {
            return Err("a multi-step program requires its original ingress preparations".into());
        }
    };
    if factory_bindings.len() != steps
        || factory_bindings
            .first()
            .is_none_or(|first| !task.original_step().is_bound_to(first))
    {
        return Err("prepared step bindings do not match the original program".into());
    }
    // The lifecycle consumes owned bindings; clone the already-prepared facts
    // without resolving inputs or materializing their original source again.
    let driver_bindings: VecDeque<_> = factory_bindings.iter().cloned().collect();
    let sandbox = worker.sandbox();
    let mut plans: Vec<crate::runs::trial::TrialPlan> = Vec::with_capacity(steps);
    for binding in factory_bindings {
        plans.push(crate::runs::trial::TrialPlan {
            verify: sandbox.verify,
            agent_budget: crate::execution::task::timing::agent_allowance(
                &worker.ctx.config,
                binding.manifest.agent_timeout,
            )
            .map_err(|error| error.to_string())?,
            networks: crate::execution::task::policy::attempt_networks(binding, sandbox)
                .map_err(|error| error.to_string())?,
        });
    }
    let budgets = worker
        .ctx
        .config
        .resolve_topology_budgets(
            task.advisory_environment
                .startup_timeout
                .map(|time| time.as_secs_f64()),
            task.topology().map(|request| &request.topology),
        )
        .map_err(|error| error.to_string())?;
    let mut svc = worker.services(&budgets);
    let execution = key.execution_identity(0);
    svc.execution = Some(&execution);
    if worker.ctx.provider.binds_trial_custody_directory() {
        svc.custody_directory = Some(trial.path().to_path_buf());
    }
    // Hold every original output directory before any session effects.
    let directories = (0..steps)
        .map(|ordinal| StepDirectory::create(trial, ordinal))
        .collect::<Result<Vec<_>, _>>()?;
    let initial_directory = &directories[0];
    let initial = worker
        .open_session(
            key,
            &factory_bindings[0],
            plans[0].agent_budget,
            worker.ctx.config.capture_raw_enabled(),
            initial_directory.custody(),
            None,
            steps,
            0,
        )
        .await?;
    let initial_provider = initial.provider_environment_override().cloned();
    svc.provider_environment_override = initial_provider.as_ref();
    svc.persistence_secrets = initial.persistence_secrets();
    svc.native_task_prompt =
        worker.ctx.config.agent.kind == crate::runs::scheduler::run_config::AgentKind::Native;
    let retire_errors = Rc::new(std::cell::Cell::new(0u64));
    let factory = EvalRunStepDriveFactory {
        worker,
        key,
        ordinals: plan
            .steps()
            .iter()
            .enumerate()
            .map(|(ordinal, step)| (std::ptr::from_ref(step), ordinal))
            .collect(),
        plans,
        bindings: factory_bindings,
        directories: &directories,
        allowance_clock: svc.allowance_clock.clone(),
        raw_capture: worker.ctx.config.capture_raw_enabled(),
        initial: std::cell::RefCell::new(Some(initial)),
        retire_errors: retire_errors.clone(),
        events,
    };
    let mut driver = crate::runs::trial::LifecycleStepDriver::new(
        &svc,
        Some(events.cancellation()),
        None,
        driver_bindings,
        factory,
    );
    let mut freeze = EvalRunStepFreeze::new(
        trial,
        &worker.ctx.plan_digest,
        &directories,
        &svc,
        Some(events.cancellation()),
    );
    let mut publisher = EvalRunStepPublisher::new(trial, &worker.ctx.plan_digest, &directories);
    let acknowledged = Rc::new(std::cell::RefCell::new(Vec::new()));
    let mut original_sink = events.clone();
    let mut sink = closure::ObservedClosures::new(&mut original_sink, acknowledged.clone());
    let outcome = crate::runs::trial::execute_step_program(
        plan,
        key,
        &worker.ctx.plan_digest,
        imported.package.source_digest(),
        &mut driver,
        &mut freeze,
        &mut publisher,
        &mut sink,
    )
    .await;
    // The driver's original task close has settled before the run returns.
    drop(driver);
    let (record, generation, was_completed) = match outcome {
        Ok(outcome) => {
            let steps = outcome.steps.len() as u32;
            let record = outcome
                .steps
                .into_iter()
                .next_back()
                .ok_or("a completed program has its final step's record")?;
            // Original verifier evidence stays exact. Parent selection below
            // consumes only the original journal owner's ACKed constituents.
            (record, steps, true)
        }
        Err(error) => {
            // A stopped program's settled record publishes as the trial's
            // terminal through the ordinary finish path.
            let (record, completed) = match error {
                crate::runs::trial::StepProgramError::Step { record, step, .. }
                | crate::runs::trial::StepProgramError::Publication { record, step, .. } => {
                    (*record, step.ordinal + 1)
                }
                other => {
                    return Err(TrialWorkerError::Other(format!(
                        "step program selection: {other}"
                    )));
                }
            };
            (record, completed, false)
        }
    };
    // The final returned record contains the original owner's close result.
    // Never overwrite the verifier witness published before physical cleanup.
    let final_step = StepKey {
        attempt: key.clone(),
        plan_digest: worker.ctx.plan_digest.clone(),
        ordinal: generation - 1,
    };
    let failed_publication = || {
        TrialReport::publication_failure(
            key,
            false,
            false,
            record.agent.as_ref().map(|outcome| outcome.stop),
            !record.teardown_errors.is_empty(),
        )
    };
    if let Err(reason) = publish_step_record(
        &directories[final_step.ordinal as usize],
        &final_step,
        &record,
        true,
    ) {
        tracing::warn!(trial = %key, %reason, "final step settlement publication failed");
        return Ok(Some(failed_publication()));
    }
    // Original cleanup and step settlement stay real and durable. The live
    // worker latch, not final NotRun or prefix arithmetic, fences the parent.
    if events.cancellation().source().is_some() {
        return Ok(None);
    }
    let closed = match closure::retain_closed(
        &publisher.witnesses.into_inner(),
        &publisher.witness_rewards.into_inner(),
        &acknowledged.borrow(),
    ) {
        Ok(closed) => closed,
        Err(_) => return Ok(Some(failed_publication())),
    };
    // Reward readiness is separate from physical settlement. A later verifier
    // exception retains a diagnostic Mean, never a successful parent score.
    let settled = was_completed
        && closed.witnesses.len() == generation as usize
        && !matches!(
            record.verification,
            VerifyRecord::NoReward { .. } | VerifyRecord::Failed(_)
        );
    let mut program = ProgramAggregate {
        schema: "aiperf.eval.program-aggregate/1".to_owned(),
        trial: key.clone(),
        plan_digest: worker.ctx.plan_digest.clone(),
        strategy: match plan.multi_step_reward_strategy() {
            Some(crate::model::wire::plan::MultiStepRewardStrategy::Final) => "final",
            Some(crate::model::wire::plan::MultiStepRewardStrategy::Mean) => "mean",
            None => return Err("the admitted program has no reward strategy".into()),
        }
        .to_owned(),
        required_steps: steps as u32,
        settled,
        steps: closed.witnesses,
        reward: None,
        diagnostic_reward: None,
    };
    program.reward = program.select(&closed.rewards)?;
    program.diagnostic_reward = program.select_diagnostic(&closed.rewards)?;
    program.validate()?;
    let retire_errors = retire_errors.get();
    let agent = record.agent.clone();
    match worker
        .finish_execution(
            key,
            relative,
            trial,
            generation,
            Some(&program),
            agent.as_ref(),
            &record,
            false,
            false,
            retire_errors,
            None,
            crate::model::core::outcome::TrialFidelity::Unspecified,
            None,
        )
        .await
    {
        Ok(report) => Ok(Some(report)),
        Err(TrialWorkerError::Other(reason)) => {
            tracing::warn!(trial = %key, %reason, "parent program publication failed");
            Ok(Some(failed_publication()))
        }
        Err(error) => Err(error),
    }
}
