// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real lifecycle/window/capture controls over the framed fake task runtime.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs::File;

use crate::execution::task::{
    harbor::{OriginalHarborStep, OriginalHarborTask},
    source_identity::TaskSourceIdentity,
};
use crate::execution::task_runtime::PreparedExternalDriverCommand;
use crate::model::wire::fresh_replay::StepInputSeal;
use crate::model::wire::plan::BenchmarkStepPlan;
use crate::model::wire::step::identity::{
    StepClosureRecord, StepClosureSink, StepKey, StepPublicationError, StepSealRecord,
};
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord;
use crate::model::wire::trial::record::{OrdinaryAgentFailure, OrdinaryAgentFailureKind};
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_core::model::exchange::redact::SecretValues;

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Shared,
    Fresh,
    Separate,
    Disabled,
    DisabledLimit,
    DisabledRefused,
    RefusedGraded,
    MissingReward,
    InvalidReward,
    WrongSeal,
    WrongFinalSeal,
    MissingCustody,
    OrdinaryGraded,
    DisabledOrdinary,
    OrdinaryMissingReward,
    PhaseRejectedShared,
    PhaseRejectedSeparate,
    PhaseRejectedDisabled,
    PhaseRejectedOrdinary,
    Timeout,
    DisabledTimeout,
    TimeoutNoReward,
    TimeoutEmptyReward,
    PreparationTimeout,
    Untimed,
    CaptureRejectedFirst,
    CaptureRejectedSecond,
    CaptureRejectedSecondFinishFailed,
    FinishFailedSecond,
    CaptureRejectedOrdinary,
    CaptureRejectedTimeout,
    CaptureCancelled,
    CaptureHardFailure,
    CaptureRejectedFirstFinishFailed,
    InitialFinishFailed,
    InitialHardFailureFinishFailed,
    InitialTimeoutFinishFailed,
    ProvisionInitialFinishFailed,
    InitialFinishCancelled,
    InitialCustodyFailed,
    InitialCustodyFinishFailed,
    InitialCustodyCancelledFinishFailed,
    CancelledBeforeCapture,
    CancelledBeforeCaptureReject,
    CancelledBeforeCaptureFinishFailed,
    CancelledExecutionFailure,
    CancelledExecutionFailureCaptureRejected,
}

impl Case {
    fn initial_custody_failure(self) -> bool {
        matches!(
            self,
            Self::InitialCustodyFailed
                | Self::InitialCustodyFinishFailed
                | Self::InitialCustodyCancelledFinishFailed
        )
    }

    fn disabled(self) -> bool {
        matches!(
            self,
            Self::Disabled
                | Self::DisabledLimit
                | Self::DisabledRefused
                | Self::DisabledOrdinary
                | Self::PhaseRejectedDisabled
                | Self::DisabledTimeout
                | Self::CaptureRejectedTimeout
        )
    }

    fn separate(self) -> bool {
        matches!(
            self,
            Self::Separate
                | Self::WrongSeal
                | Self::WrongFinalSeal
                | Self::MissingCustody
                | Self::PhaseRejectedSeparate
        ) || self.disabled()
    }

    fn ordinary_failure(self) -> bool {
        matches!(
            self,
            Self::OrdinaryGraded
                | Self::DisabledOrdinary
                | Self::OrdinaryMissingReward
                | Self::PhaseRejectedOrdinary
                | Self::CaptureRejectedOrdinary
        )
    }

    fn phase_rejected(self) -> bool {
        matches!(
            self,
            Self::PhaseRejectedShared
                | Self::PhaseRejectedSeparate
                | Self::PhaseRejectedDisabled
                | Self::PhaseRejectedOrdinary
        )
    }

    fn host_timeout(self) -> bool {
        matches!(
            self,
            Self::Timeout
                | Self::DisabledTimeout
                | Self::TimeoutNoReward
                | Self::TimeoutEmptyReward
                | Self::InitialTimeoutFinishFailed
                | Self::CaptureRejectedTimeout
        )
    }

    fn first_stop(self) -> AgentStopReason {
        match self {
            Self::DisabledLimit => AgentStopReason::Limit {
                limit: aiperf_core::model::agent::limits::AgentLimitKind::ModelCalls,
            },
            Self::DisabledRefused | Self::RefusedGraded => AgentStopReason::ProviderFailed {
                class: aiperf_core::model::agent::stop::ProviderFailureClass::Refused,
            },
            _ => AgentStopReason::Submitted,
        }
    }
}

struct BorrowedAgent<'a> {
    events: &'a RefCell<Vec<String>>,
    scope: PersistenceSecrets,
}

struct Factory<'a> {
    case: Case,
    state: &'a FakeContainerState,
    clock: &'a Rc<dyn Clock>,
    cancellation: Option<&'a CancelLatch>,
    events: &'a RefCell<Vec<String>>,
    directories: &'a [File],
    initial_runtime: &'a RefCell<Option<Rc<crate::execution::task_runtime::TaskRuntime>>>,
}

impl<'a> StepDriveFactory for Factory<'a> {
    type Agent = BorrowedAgent<'a>;

    fn step_plan(&mut self, step: &BenchmarkStepPlan) -> TrialPlan {
        let mut plan = plan(if self.case == Case::Fresh {
            VerifyMode::Fresh
        } else {
            VerifyMode::Authored
        });
        if self.case.host_timeout() && step.name() == "one" {
            plan.agent_budget = Some(Duration::ZERO);
        } else if self.case == Case::Untimed {
            plan.agent_budget = None;
        }
        plan
    }

    fn verification_selection(&mut self, step: &BenchmarkStepPlan) -> StepVerificationSelection {
        self.events
            .borrow_mut()
            .push(format!("select:{}", step.name()));
        if self.case.disabled() {
            StepVerificationSelection::Disabled
        } else {
            StepVerificationSelection::Enabled
        }
    }

    fn step_custody(&mut self, step: &BenchmarkStepPlan) -> Result<File, StageFailure> {
        // MissingCustody exercises verifier readback failure, not the initial
        // resource's genuine held-directory acquisition before its effects.
        let is_initial = !self
            .events
            .borrow()
            .iter()
            .any(|event| event.starts_with("custody:"));
        self.events
            .borrow_mut()
            .push(format!("custody:{}", step.name()));
        if self.case.initial_custody_failure() {
            assert!(is_initial);
            if self.case == Case::InitialCustodyCancelledFinishFailed {
                self.cancellation.unwrap().fire(CancelSource::Operator);
            }
            return Err(StageFailure {
                stage: TrialStage::Provision,
                reason: "fixture original initial custody unavailable".into(),
                admission: Some(AdmissionFailure::Refused),
            });
        }
        if self.case == Case::MissingCustody && !is_initial {
            return Err(StageFailure {
                stage: TrialStage::Verify,
                reason: "fixture original capture custody unavailable".into(),
                admission: None,
            });
        }
        Ok(self.directories[usize::from(step.name() == "two")]
            .try_clone()
            .unwrap())
    }

    async fn run_initial(
        &mut self,
        _: &BenchmarkStepPlan,
        dispatcher: Rc<dyn ToolDispatcher>,
        wall: Option<u64>,
        deadline: Option<ClockDeadline>,
        _: Option<String>,
        _: Option<PreparedExternalDriverCommand>,
        runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> AgentPhaseOutcome {
        assert!(
            !self.case.initial_custody_failure(),
            "failed initial custody never calls the Agent"
        );
        assert!(
            !self.case.host_timeout(),
            "an expired host allowance never calls the Agent"
        );
        if self.case == Case::Untimed {
            assert!(wall.is_none());
            assert!(deadline.is_none());
        }
        assert!(runtime.command_context().is_ok());
        assert!(self.initial_runtime.replace(Some(runtime)).is_none());
        if matches!(
            self.case,
            Case::CancelledExecutionFailure | Case::CancelledExecutionFailureCaptureRejected
        ) {
            self.events.borrow_mut().push("initial".into());
            return AgentPhaseOutcome::ExecutionFailure(Box::new(EvalExecutionError::Cancelled));
        }
        // A reported error does not itself invalidate the actual resource;
        // authorized cleanup still requires a genuine original quiescence.
        if matches!(
            self.case,
            Case::CaptureHardFailure | Case::InitialHardFailureFinishFailed
        ) {
            self.events.borrow_mut().push("initial".into());
            return AgentPhaseOutcome::RuntimeFailure(TaskRuntimeError::Uncertain);
        }
        assert_eq!(self.state.live_containers(), 1);
        assert_eq!(
            write_answer(dispatcher.clone(), 1_000_000_000).await,
            ToolTermination::Exited { code: 0 }
        );
        if matches!(
            self.case,
            Case::CancelledBeforeCapture
                | Case::CancelledBeforeCaptureReject
                | Case::CancelledBeforeCaptureFinishFailed
        ) {
            self.cancellation.unwrap().fire(CancelSource::Operator);
        }
        self.events.borrow_mut().push("initial".into());
        if self.case.ordinary_failure() {
            let call = ToolCall {
                call_id: aiperf_core::model::exchange::wire::ToolCallId::new("ordinary-agent-exit")
                    .unwrap(),
                name: "bash".into(),
                args: bytes::Bytes::from_static(br#"{"command":"exit 17"}"#),
            };
            let stop = CancelLatch::new();
            let result = dispatcher
                .dispatch(
                    &call,
                    &ToolCallContext {
                        max_parallel_tool_calls:
                            aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(1_000_000_000),
                    },
                )
                .await;
            assert_eq!(result.termination, ToolTermination::Exited { code: 17 });
            return AgentPhaseOutcome::OrdinaryFailure {
                failure: OrdinaryAgentFailure {
                    kind: OrdinaryAgentFailureKind::OrdinaryExit,
                    failure: StageFailure {
                        stage: TrialStage::Agent,
                        reason: format!("Agent exited 17 fixture-private {}", "x".repeat(5000)),
                        admission: None,
                    },
                },
                outcome: None,
            };
        }
        let mut result = outcome();
        result.stop = self.case.first_stop();
        AgentPhaseOutcome::Session(Box::new(result))
    }

    async fn finish_initial(
        &mut self,
        step: &BenchmarkStepPlan,
        stage: &mut AgentStage,
    ) -> Result<(), StageFailure> {
        assert_eq!(step.name(), "one");
        assert!(
            !self
                .events
                .borrow()
                .iter()
                .any(|event| event == "finish-initial")
        );
        assert_eq!(
            self.state.live_containers(),
            usize::from(matches!(stage, AgentStage::Frozen(_)))
        );
        self.events.borrow_mut().push("finish-initial".into());
        if self.case == Case::InitialFinishCancelled {
            self.cancellation.unwrap().fire(CancelSource::Operator);
        }
        if matches!(
            self.case,
            Case::CaptureRejectedFirstFinishFailed
                | Case::InitialFinishFailed
                | Case::InitialHardFailureFinishFailed
                | Case::InitialTimeoutFinishFailed
                | Case::ProvisionInitialFinishFailed
                | Case::InitialCustodyFinishFailed
                | Case::InitialCustodyCancelledFinishFailed
                | Case::CancelledBeforeCaptureFinishFailed
        ) {
            return Err(StageFailure {
                stage: TrialStage::Agent,
                reason: "fixture initial session publication failed".into(),
                admission: None,
            });
        }
        Ok(())
    }

    async fn publish_completed(
        &mut self,
        step: &BenchmarkStepPlan,
        record: &TrialRecord,
        original: &OriginalHarborStep,
        _: &OwnedTaskIdentity,
    ) -> Result<(), StageFailure> {
        assert_eq!(step.name(), "two");
        assert_eq!(original.ordinal(), 0);
        assert_eq!(
            self.state.live_containers(),
            1,
            "original Agent stays live across nonfinal verification"
        );
        if self.case.disabled() {
            assert!(matches!(record.verification, VerifyRecord::NotRun { .. }));
        } else if self.case.host_timeout() {
            assert!(record.agent.is_none());
            assert_eq!(
                record.agent_failure.as_ref().unwrap().kind,
                OrdinaryAgentFailureKind::Timeout
            );
            assert_eq!(
                record.reward(),
                if self.case == Case::TimeoutEmptyReward {
                    None
                } else {
                    Some(0.0)
                }
            );
        } else {
            assert_eq!(record.reward(), Some(1.0));
        }
        self.events.borrow_mut().push("publish".into());
        Ok(())
    }

    async fn prepare_agent(
        &mut self,
        _: &BenchmarkStepPlan,
        scope: PersistenceSecrets,
    ) -> Result<
        (
            Self::Agent,
            Option<ProviderEnvironmentOverride>,
            CancelLatch,
            Option<ExternalDriverRequest>,
        ),
        StageFailure,
    > {
        assert_eq!(
            self.events.borrow().last().map(String::as_str),
            Some("publish")
        );
        self.events.borrow_mut().push("prepare".into());
        Ok((
            BorrowedAgent {
                events: self.events,
                scope,
            },
            None,
            CancelLatch::new(),
            None,
        ))
    }

    async fn run_agent(
        &mut self,
        _: &BenchmarkStepPlan,
        agent: &mut Self::Agent,
        dispatcher: Rc<dyn ToolDispatcher>,
        _: Option<u64>,
        _: Option<ClockDeadline>,
        _: Option<String>,
        _: Option<PreparedExternalDriverCommand>,
        runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> AgentPhaseOutcome {
        {
            let initial = self.initial_runtime.borrow();
            if let Some(initial) = initial.as_ref() {
                assert!(!Rc::ptr_eq(initial, &runtime));
                assert_eq!(runtime.identity(), initial.identity());
                assert!(
                    initial.command_context().is_err(),
                    "the old window is retired"
                );
            } else {
                assert!(
                    self.case.host_timeout(),
                    "only an uncalled Agent lacks its returned runtime"
                );
            }
            assert!(runtime.command_context().is_ok());
        }
        assert!(std::ptr::eq(agent.events, self.events));
        assert_eq!(
            self.events.borrow().last().map(String::as_str),
            Some("prepare")
        );
        assert_eq!(
            write_answer(dispatcher, 1_000_000_000).await,
            ToolTermination::Exited { code: 0 }
        );
        agent.scope.register_model("successor", 0, false).unwrap();
        agent.events.borrow_mut().push("run".into());
        AgentPhaseOutcome::Session(Box::new(outcome()))
    }

    async fn finish_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        agent: Self::Agent,
        stage: &mut AgentStage,
    ) -> Result<(), StageFailure> {
        if matches!(
            self.case,
            Case::CaptureRejectedSecond | Case::CaptureRejectedSecondFinishFailed
        ) {
            assert!(matches!(stage, AgentStage::Terminal(_)));
        } else {
            assert!(matches!(stage, AgentStage::Frozen(_)));
        }
        assert_eq!(
            agent.scope.model_privacy("successor", 0).unwrap(),
            Some(false)
        );
        assert_eq!(
            agent.events.borrow().last(),
            Some(&format!("quiesced:{}", step.name()))
        );
        agent.events.borrow_mut().push("finish".into());
        if matches!(
            self.case,
            Case::CaptureRejectedSecondFinishFailed | Case::FinishFailedSecond
        ) {
            return Err(StageFailure {
                stage: TrialStage::Agent,
                reason: "fixture successor artifact publication failed".into(),
                admission: None,
            });
        }
        Ok(())
    }

    async fn capture_quiesced(
        &mut self,
        step: &BenchmarkStepPlan,
        agent: Option<&mut Self::Agent>,
        capture: crate::runs::trial::QuiescedAgentCapture<'_>,
    ) -> Result<(), StageFailure> {
        assert_eq!(agent.is_some(), step.name() == "two");
        if let Some(agent) = agent {
            assert!(std::ptr::eq(agent.events, self.events));
            assert_eq!(
                agent.scope.model_privacy("successor", 0).unwrap(),
                Some(false)
            );
        }
        assert_eq!(self.state.live_containers(), 1);
        assert!(
            capture.record().artifacts.is_empty(),
            "capture precedes declared collection"
        );
        assert!(
            capture.record().patch.is_none(),
            "capture precedes patch freeze"
        );
        assert_eq!(
            capture.record().image_id.as_deref(),
            Some(capture.identity().image.as_str())
        );
        assert_eq!(
            capture.verification_selection() == StepVerificationSelection::Disabled,
            capture.record().verification_authority.is_none()
        );
        if self.case == Case::PreparationTimeout {
            assert!(capture.record().agent.is_none());
            if self
                .cancellation
                .is_some_and(|latch| latch.source().is_some())
            {
                assert!(capture.record().agent_failure.is_none());
            } else {
                assert_eq!(
                    capture.record().agent_failure.as_ref().unwrap().kind,
                    OrdinaryAgentFailureKind::Timeout
                );
            }
        } else {
            assert_eq!(
                capture.verification_selection() == StepVerificationSelection::Disabled,
                self.case.disabled()
            );
        }
        if self.case == Case::Fresh && step.name() == "two" {
            assert_eq!(
                self.state
                    .file_contents(&capture.identity().resource, "/work/setup-count")
                    .as_deref(),
                Some("1")
            );
            assert!(
                self.state
                    .file_contents(&capture.identity().resource, "/work/grader-only")
                    .is_none(),
                "independent grader must not mutate original Agent"
            );
        }
        let initial = self.initial_runtime.borrow().as_ref().cloned();
        if step.name() == "one"
            && let Some(runtime) = initial
        {
            let command = runtime
                .command(CommandPurpose::Agent, vec!["/bin/true".into()])
                .unwrap();
            assert!(matches!(
                runtime
                    .start(
                        command,
                        &Deadline::from_timeout(self.clock.clone(), Duration::from_secs(1))
                    )
                    .await,
                Err(TaskRuntimeError::Phase)
            ));
        }
        self.events
            .borrow_mut()
            .push(format!("quiesced:{}", step.name()));
        if self.case == Case::CaptureCancelled
            || (self.case == Case::CaptureRejectedSecond && step.name() == "two")
        {
            self.cancellation.unwrap().fire(CancelSource::Operator);
        }
        if matches!(
            self.case,
            Case::CaptureRejectedFirst
                | Case::CaptureRejectedFirstFinishFailed
                | Case::CancelledBeforeCaptureReject
                | Case::CancelledExecutionFailureCaptureRejected
                | Case::CaptureRejectedOrdinary
                | Case::CaptureRejectedTimeout
        ) || (matches!(
            self.case,
            Case::CaptureRejectedSecond | Case::CaptureRejectedSecondFinishFailed
        ) && step.name() == "two")
        {
            return Err(StageFailure {
                stage: TrialStage::Freeze,
                reason: "fixture quiesced capture rejected".into(),
                admission: Some(AdmissionFailure::Refused),
            });
        }
        Ok(())
    }

    async fn prepare_verification(
        &mut self,
        step: &BenchmarkStepPlan,
        selection: StepVerificationSelection,
        record: &TrialRecord,
    ) -> Result<(), StageFailure> {
        assert_eq!(self.state.live_containers(), 1);
        assert_eq!(
            self.events.borrow().last(),
            Some(&format!("sealed:{}", step.name()))
        );
        assert_eq!(
            self.events
                .borrow()
                .iter()
                .filter(|event| **event == format!("select:{}", step.name()))
                .count(),
            1,
            "verification uses the original admission selection"
        );
        assert_eq!(
            selection == StepVerificationSelection::Disabled,
            self.case.disabled()
        );
        assert_eq!(
            record.agent_failure.is_some(),
            (self.case.ordinary_failure() || self.case.host_timeout()) && step.name() == "one"
        );
        assert_eq!(record.reward(), None);
        self.events
            .borrow_mut()
            .push(format!("phase-check:{}", step.name()));
        if self.case.phase_rejected() {
            return Err(StageFailure {
                stage: TrialStage::Verify,
                reason: "fixture original capture phase rejected".into(),
                admission: Some(AdmissionFailure::Refused),
            });
        }
        Ok(())
    }

    async fn agent_closed(
        &mut self,
        step: &BenchmarkStepPlan,
        _: ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), FreshVerifyPublicationError> {
        assert_eq!(step.name(), "two");
        assert_eq!(
            self.state.live_containers(),
            0,
            "original Agent must close before final Separate verifier opens"
        );
        assert_eq!(
            self.state
                .log()
                .iter()
                .filter(|entry| entry.starts_with("create:"))
                .count(),
            2,
            "only the Agent and nonfinal verifier have opened"
        );
        self.events.borrow_mut().push("agent-closed".into());
        Ok(())
    }
}

fn source(root: &tempfile::TempDir, case: Case) -> std::path::PathBuf {
    let source = root.path().join("task");
    for directory in ["environment", "tests", "steps/one", "steps/two"] {
        std::fs::create_dir_all(source.join(directory)).unwrap();
    }
    let verifier = if case.separate() {
        "[verifier]\nenvironment_mode = 'separate'\n[verifier.environment]\ndocker_image = 'grader:fixture'\nworkdir = '/work'\nnetwork_mode = 'no-network'\n"
    } else {
        ""
    };
    let manifest = format!(
        "schema_version = '1.0'\nmulti_step_reward_strategy = 'mean'\nartifacts = ['/work/answer.txt']\n[environment]\nworkdir = '/work'\nnetwork_mode = 'no-network'\n{verifier}\n[[steps]]\nname = 'one'\n[[steps]]\nname = 'two'\n"
    );
    // This actual clean-Disabled journey must continue despite absent reward
    // and a nonempty authored threshold, not because a gate is absent/empty.
    let manifest = if case == Case::DisabledLimit {
        manifest.replace("name = 'one'", "name = 'one'\nmin_reward = 1.0")
    } else {
        manifest
    };
    let manifest = if case == Case::PreparationTimeout {
        manifest.replace(
            "[environment]\n",
            "[environment]\nskills_dir = '/work/skills'\n",
        )
    } else {
        manifest
    };
    std::fs::write(source.join("task.toml"), manifest).unwrap();
    for (path, contents) in [
        ("environment/Dockerfile", "FROM fixture\n"),
        (
            "environment/fake-image.json",
            r#"{"task":"networks","workdir":"/work","files":{}}"#,
        ),
        ("tests/test.sh", "exit 0\n"),
        ("tests/fake-expect.json", r#"{"answer.txt":"42"}"#),
        (
            "tests/fake-image.json",
            r#"{"task":"grader","workdir":"/work","files":{"/tests/test.sh":"bundled verifier","/tests/fake-expect.json":"{\"/work/answer.txt\":\"42\"}"}}"#,
        ),
        ("steps/one/instruction.md", "first"),
        ("steps/two/instruction.md", "second"),
    ] {
        std::fs::write(source.join(path), contents).unwrap();
    }
    if case == Case::Fresh {
        std::fs::create_dir_all(source.join("steps/one/workdir")).unwrap();
        std::fs::write(
            source.join("steps/one/workdir/setup.sh"),
            crate::runs::trial::fake::FRESH_SETUP_FIXTURE,
        )
        .unwrap();
        std::fs::write(
            source.join("tests/test.sh"),
            format!("{}\nexit 0\n", crate::runs::trial::fake::FRESH_GRADER_WRITE),
        )
        .unwrap();
        std::fs::write(
            source.join("tests/fake-expect.json"),
            r#"{"/work/answer.txt":"42","/work/setup-count":"1","/work/grader-only":"grader"}"#,
        )
        .unwrap();
    }
    source
}

// Real held-file publication ports for the composed control, not the suite journal.
struct DiskFreeze<'a, 'svc> {
    directories: &'a [File],
    svc: &'a TrialServices<'svc>,
    io_cancellation: &'a CancelLatch,
    cancellation: Option<&'a CancelLatch>,
}
struct DiskWitness<'a>(&'a [File]);
struct DiskSink<'a> {
    directories: &'a [File],
    events: &'a RefCell<Vec<String>>,
    fail_closure: Option<u32>,
}

fn write_step_record(
    directory: &File,
    name: &str,
    record: &impl serde::Serialize,
) -> Result<(), StepPublicationError> {
    let bytes = serde_json::to_vec(record).map_err(|_| StepPublicationError::NotDurable)?;
    aiperf_core::fsio::artifact_file::write_create_new_at(directory, name, &bytes)
        .map_err(|_| StepPublicationError::NotDurable)?;
    directory
        .sync_all()
        .map_err(|_| StepPublicationError::NotDurable)
}

#[async_trait::async_trait(?Send)]
impl StepArtifactFreeze for DiskFreeze<'_, '_> {
    async fn freeze_step_artifacts(
        &mut self,
        step: &StepKey,
        record: &TrialRecord,
    ) -> Result<StepInputSeal, EvalExecutionError> {
        let seal = crate::runs::trial::fresh_replay::persist_step_inputs_at(
            self.svc,
            Some(self.io_cancellation),
            &self.directories[step.ordinal as usize],
            step,
            record,
        )
        .await
        .map_err(|_| {
            EvalExecutionError::ProcessFailure("fixture capture publication failed".into())
        })?;
        if let Some(cancellation) = self.cancellation {
            cancellation.fire(CancelSource::Operator);
        }
        Ok(seal)
    }
}

#[async_trait::async_trait(?Send)]
impl StepVerificationPublisher for DiskWitness<'_> {
    async fn publish_witness(
        &mut self,
        step: &StepKey,
        record: &TrialRecord,
    ) -> Result<RunRelativePath, StepPublicationError> {
        // Only actual retained observations; no decoded record recreates custody.
        write_step_record(
            &self.0[step.ordinal as usize],
            "witness.json",
            &serde_json::json!({
                "agent_returned": record.agent.is_some(),
                "agent_failure": record.agent_failure,
                "reference_solution": record.reference_solution,
                "verification": record.verification,
            }),
        )?;
        step.attempt
            .directory()
            .join(&format!("step-{}", step.ordinal))
            .and_then(|path| path.join("witness.json"))
            .map_err(|_| StepPublicationError::NotDurable)
    }
}

#[async_trait::async_trait(?Send)]
impl StepClosureSink for DiskSink<'_> {
    async fn publish_seal(&mut self, seal: StepSealRecord) -> Result<(), StepPublicationError> {
        write_step_record(
            &self.directories[seal.step.ordinal as usize],
            "seal.json",
            &seal,
        )?;
        // Unlike the direct-driver fixture, this event follows an actual synced
        // seal from execute_step_program's publication port.
        self.events
            .borrow_mut()
            .push(format!("sealed:{}", seal.name));
        Ok(())
    }

    async fn publish_closure(
        &mut self,
        closure: StepClosureRecord,
    ) -> Result<(), StepPublicationError> {
        if self.fail_closure == Some(closure.step.ordinal) {
            return Err(StepPublicationError::NotDurable);
        }
        write_step_record(
            &self.directories[closure.step.ordinal as usize],
            "closure.json",
            &closure,
        )?;
        self.events
            .borrow_mut()
            .push(format!("closed:{}", closure.step.ordinal));
        Ok(())
    }
}

fn ready_budgets() -> crate::model::wire::budget::ResolvedBudgets {
    crate::model::wire::budget::ResolvedBudgets {
        policy: crate::model::wire::budget::BudgetPolicy::ReadyV2,
        admission_wait_seconds: Some(600.0),
        agent_provision_seconds: Some(600.0),
        verifier_provision_seconds: Some(600.0),
        sources: [crate::model::wire::budget::BudgetSource::HarborDefault; 3],
    }
}

#[tokio::test(flavor = "current_thread")]
async fn native_preparation_keeps_consumed_positive_allowance_and_shutdown_precedence() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for verification in [
                StepVerificationSelection::Enabled,
                StepVerificationSelection::Disabled,
            ] {
                for (cancelled, already_closed) in [(false, false), (true, false), (true, true)] {
                    let root = tempfile::tempdir().unwrap();
                    let source = source(&root, Case::PreparationTimeout);
                    let imported = HarborImporter::new(&NativeSourceAcquirer)
                        .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                        .unwrap();
                    let member = TaskSourceIdentity::from_package(&imported, "networks");
                    let original = OriginalHarborTask::materialize(imported).unwrap();
                    let task = original.bind_step(member, 0, None).unwrap();
                    let state = FakeContainerState::new(FakeScript::default());
                    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                    let phase = Rc::new(aiperf_core::clock::SimClock::new());
                    let allowance_clock: Rc<dyn Clock> = phase.clone();
                    let worker =
                        HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                            .unwrap();
                    let budgets = ready_budgets();
                    let mut svc = worker.services(&clock);
                    svc.allowance_clock = &allowance_clock;
                    svc.budgets = Some(&budgets);
                    svc.native_task_prompt = true;
                    let mut plan = plan(VerifyMode::Authored);
                    plan.agent_budget = Some(Duration::from_secs(3));
                    let mut opened = provision_stage(
                        &task,
                        plan,
                        verification,
                        &svc,
                        None,
                        ProvisionPurpose::Agent,
                        None,
                    )
                    .await
                    .unwrap_or_else(|record| panic!("provision failed: {:?}", record.verification));
                    opened.start_agent_allowance(&svc);
                    assert_eq!(
                        opened.budget.as_ref().unwrap().remaining().unwrap(),
                        Duration::from_secs(3)
                    );
                    // Consume the original positive phase clock before preparation
                    // resumes. It must not restart that allowance or return a session.
                    phase.advance_to(3_000_000_000);
                    let cancellation = CancelLatch::new();
                    if cancelled {
                        cancellation.fire(CancelSource::Operator);
                    }
                    if already_closed {
                        assert!(opened.resource.close(&mut opened.record).await);
                        assert_eq!(state.live_containers(), 0);
                    }
                    let pending = execute_opened_agent_stage(
                        &task,
                        &svc,
                        Some(&cancellation),
                        None,
                        opened,
                        StepWorkKind::Agent,
                        async |_, _, _, _, _, _| panic!("expired preparation called the Agent"),
                    )
                    .await;
                    let events = RefCell::new(Vec::new());
                    let initial_runtime = RefCell::new(None);
                    let output_root =
                        aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path())
                            .unwrap();
                    let directories = [
                        aiperf_core::fsio::artifact_file::create_private_directory_at(
                            &output_root,
                            "initial-step-0",
                        )
                        .unwrap(),
                    ];
                    let mut factory = Factory {
                        case: Case::PreparationTimeout,
                        state: &state,
                        clock: &clock,
                        cancellation: Some(&cancellation),
                        events: &events,
                        directories: &directories,
                        initial_runtime: &initial_runtime,
                    };
                    let step = &task.imported().unwrap().package.execution_plan().steps()[0];
                    let stage = pending
                        .capture_and_finish(
                            &task,
                            &svc,
                            Some(&cancellation),
                            &mut factory,
                            async |factory, capture| {
                                assert!(
                                    !already_closed,
                                    "closed original resource cannot mint capture authority"
                                );
                                factory.capture_quiesced(step, None, capture).await
                            },
                        )
                        .await;
                    assert_eq!(
                        events.borrow().len(),
                        usize::from(!already_closed),
                        "only real original quiescence permits cleanup after cancellation"
                    );
                    let record = if cancelled {
                        let AgentStage::Terminal(record) = stage else {
                            panic!("shutdown was downgraded to timeout")
                        };
                        assert_eq!(
                            record.verification,
                            stage_failed(
                                TrialStage::Agent,
                                "Agent execution cancelled before preparation"
                            )
                        );
                        assert!(record.agent_failure.is_none());
                        assert_eq!(
                            record.secondary_stage_failures.len(),
                            usize::from(already_closed)
                        );
                        if already_closed {
                            assert_eq!(
                                record.secondary_stage_failures[0],
                                StageFailure {
                                    stage: TrialStage::Freeze,
                                    reason: TaskRuntimeError::Closed.to_string(),
                                    admission: None,
                                }
                            );
                        }
                        assert!(record.artifacts.is_empty());
                        assert!(record.patch.is_none());
                        *record
                    } else {
                        let AgentStage::Frozen(frozen) = stage else {
                            panic!("ordinary preparation timeout did not freeze")
                        };
                        assert!(frozen.record().agent.is_none());
                        assert_eq!(
                            frozen.record().agent_failure.as_ref().unwrap().kind,
                            OrdinaryAgentFailureKind::Timeout
                        );
                        if verification == StepVerificationSelection::Disabled {
                            match frozen.skip_disabled_step().await {
                                Err(record) => *record,
                                Ok(_) => panic!("an actual timeout minted DisabledClean"),
                            }
                        } else {
                            let verified = frozen
                                .verify_shared_step(&task, &svc, None)
                                .await
                                .unwrap_or_else(|record| {
                                    panic!("untouched grading failed: {:?}", record.verification)
                                });
                            assert_eq!(verified.record().reward(), Some(0.0));
                            verified.close().await
                        }
                    };
                    assert!(record.agent.is_none());
                    assert!(record.teardown_errors.is_empty());
                    assert_eq!(state.live_containers(), 0);
                    if cancelled || verification == StepVerificationSelection::Disabled {
                        assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                    }
                    worker.close().await;
                }
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn initial_finalization_covers_frozen_and_terminal_returns_without_fabricating_quiescence() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for case in [
                Case::Shared,
                Case::CaptureRejectedFirstFinishFailed,
                Case::InitialFinishFailed,
                Case::InitialHardFailureFinishFailed,
                Case::InitialTimeoutFinishFailed,
                Case::ProvisionInitialFinishFailed,
                Case::InitialFinishCancelled,
                Case::InitialCustodyFailed,
                Case::InitialCustodyFinishFailed,
                Case::InitialCustodyCancelledFinishFailed,
                Case::CaptureCancelled,
                Case::CancelledBeforeCaptureFinishFailed,
            ] {
                let root = tempfile::tempdir().unwrap();
                let source = source(&root, case);
                let imported = HarborImporter::new(&NativeSourceAcquirer)
                    .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                    .unwrap();
                let live = imported.package.live_execution_plan().unwrap();
                let member = TaskSourceIdentity::from_package(&imported, "networks");
                let original = OriginalHarborTask::materialize(imported).unwrap();
                let binding = original.bind_step(member, 0, None).unwrap();
                let faults = if case == Case::ProvisionInitialFinishFailed {
                    vec![FakeFault {
                        task: "networks".into(),
                        op: FakeOperation::AdmissionRefused,
                        times: 1,
                    }]
                } else {
                    Vec::new()
                };
                let state = FakeContainerState::new(FakeScript {
                    faults,
                    ..Default::default()
                });
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let budgets = ready_budgets();
                let mut svc = worker.services(&clock);
                svc.budgets = Some(&budgets);
                let cancellation = CancelLatch::new();
                let events = RefCell::new(Vec::new());
                let initial_runtime = RefCell::new(None);
                let output_root =
                    aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path())
                        .unwrap();
                let directories = [
                    aiperf_core::fsio::artifact_file::create_private_directory_at(
                        &output_root,
                        "initial-step-0",
                    )
                    .unwrap(),
                ];
                let factory = Factory {
                    case,
                    state: &state,
                    clock: &clock,
                    cancellation: Some(&cancellation),
                    events: &events,
                    directories: &directories,
                    initial_runtime: &initial_runtime,
                };
                let mut driver = LifecycleStepDriver::new(
                    &svc,
                    Some(&cancellation),
                    None,
                    VecDeque::from([binding]),
                    factory,
                );
                let observed = match driver.freeze_step(&live.steps()[0]).await {
                    StepFreeze::Frozen(record) => {
                        assert_eq!(case, Case::Shared);
                        record
                    }
                    StepFreeze::Terminal(record) => {
                        assert_ne!(case, Case::Shared);
                        record
                    }
                };
                assert_eq!(
                    events
                        .borrow()
                        .iter()
                        .filter(|event| event.as_str() == "finish-initial")
                        .count(),
                    1
                );
                let record = driver.settle_uncontinued_step().await;
                assert_eq!(record.verification, observed.verification);
                assert_eq!(
                    record.secondary_stage_failures,
                    observed.secondary_stage_failures
                );
                assert_eq!(record.agent, observed.agent);
                assert_eq!(state.live_containers(), 0);
                assert!(record.teardown_errors.is_empty());
                let secondary = matches!(
                    case,
                    Case::CaptureRejectedFirstFinishFailed
                        | Case::InitialHardFailureFinishFailed
                        | Case::ProvisionInitialFinishFailed
                        | Case::InitialCustodyFinishFailed
                        | Case::InitialCustodyCancelledFinishFailed
                        | Case::CancelledBeforeCaptureFinishFailed
                );
                let finish_failure = StageFailure {
                    stage: TrialStage::Agent,
                    reason: "fixture initial session publication failed".into(),
                    admission: None,
                };
                assert_eq!(
                    record.secondary_stage_failures,
                    if secondary {
                        vec![finish_failure.clone()]
                    } else {
                        Vec::new()
                    }
                );
                match case {
                    Case::InitialCustodyFailed
                    | Case::InitialCustodyFinishFailed
                    | Case::InitialCustodyCancelledFinishFailed => {
                        assert_eq!(
                            record.verification,
                            VerifyRecord::Failed(StageFailure {
                                stage: TrialStage::Provision,
                                reason: "fixture original initial custody unavailable".into(),
                                admission: Some(AdmissionFailure::Refused),
                            })
                        );
                        assert!(record.image_id.is_none());
                        assert!(record.agent.is_none());
                        assert!(initial_runtime.borrow().is_none());
                        assert!(!state.log().iter().any(
                            |entry| entry.starts_with("create:") || entry.starts_with("agent:")
                        ));
                    }
                    Case::Shared
                    | Case::InitialFinishCancelled
                    | Case::CaptureCancelled
                    | Case::CancelledBeforeCaptureFinishFailed => {
                        assert!(matches!(record.verification, VerifyRecord::NotRun { .. }))
                    }
                    Case::CaptureRejectedFirstFinishFailed => assert_eq!(
                        record.verification,
                        VerifyRecord::Failed(StageFailure {
                            stage: TrialStage::Freeze,
                            reason: "fixture quiesced capture rejected".into(),
                            admission: Some(AdmissionFailure::Refused)
                        })
                    ),
                    Case::InitialHardFailureFinishFailed => {
                        let VerifyRecord::Failed(failure) = &record.verification else {
                            panic!("unexpected test case")
                        };
                        assert_eq!(failure.stage, TrialStage::Agent);
                        assert!(failure.admission.is_none());
                        assert_ne!(failure.reason, finish_failure.reason);
                    }
                    Case::ProvisionInitialFinishFailed => {
                        let VerifyRecord::Failed(failure) = &record.verification else {
                            panic!("unexpected test case")
                        };
                        assert_eq!(failure.stage, TrialStage::Provision);
                        assert_eq!(failure.admission, Some(AdmissionFailure::Refused));
                    }
                    _ => assert_eq!(record.verification, VerifyRecord::Failed(finish_failure)),
                }
                let no_quiescence =
                    case == Case::ProvisionInitialFinishFailed || case.initial_custody_failure();
                assert_eq!(
                    events
                        .borrow()
                        .iter()
                        .filter(|event| event.starts_with("quiesced:"))
                        .count(),
                    usize::from(!no_quiescence)
                );
                if case == Case::InitialTimeoutFinishFailed {
                    assert!(record.agent.is_none());
                    assert_eq!(
                        record.agent_failure.as_ref().unwrap().kind,
                        OrdinaryAgentFailureKind::Timeout
                    );
                } else {
                    assert!(record.agent_failure.is_none());
                    assert_eq!(
                        record.agent.is_some(),
                        !matches!(
                            case,
                            Case::InitialHardFailureFinishFailed
                                | Case::ProvisionInitialFinishFailed
                                | Case::InitialCustodyFailed
                                | Case::InitialCustodyFinishFailed
                                | Case::InitialCustodyCancelledFinishFailed
                        )
                    );
                }
                assert!(!events.borrow().iter().any(|event| event == "prepare"));
                assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                worker.close().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn singleton_callbacks_borrow_the_same_original_state_before_collection() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for case in [
                Case::Shared,
                Case::Timeout,
                Case::DisabledTimeout,
                Case::CaptureRejectedFirst,
                Case::CaptureRejectedOrdinary,
                Case::CaptureCancelled,
                Case::CaptureHardFailure,
                Case::CancelledBeforeCapture,
                Case::CancelledBeforeCaptureReject,
                Case::CancelledExecutionFailure,
                Case::CancelledExecutionFailureCaptureRejected,
            ] {
                let root = tempfile::tempdir().unwrap();
                let source = source(&root, case);
                let imported = HarborImporter::new(&NativeSourceAcquirer)
                    .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                    .unwrap();
                let live = imported.package.live_execution_plan().unwrap();
                let member = TaskSourceIdentity::from_package(&imported, "networks");
                let original = OriginalHarborTask::materialize(imported).unwrap();
                let binding = original.bind_step(member, 0, None).unwrap();
                let step = &live.steps()[0];
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let budgets = ready_budgets();
                let mut svc = worker.services(&clock);
                svc.budgets = Some(&budgets);
                let cancellation = CancelLatch::new();
                let events = RefCell::new(Vec::new());
                let initial_runtime = RefCell::new(None);
                let output_root =
                    aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path())
                        .unwrap();
                let directories = [
                    aiperf_core::fsio::artifact_file::create_private_directory_at(
                        &output_root,
                        "initial-step-0",
                    )
                    .unwrap(),
                ];
                let mut factory = Factory {
                    case,
                    state: &state,
                    clock: &clock,
                    cancellation: Some(&cancellation),
                    events: &events,
                    directories: &directories,
                    initial_runtime: &initial_runtime,
                };
                let original_state = std::ptr::from_ref(&factory);
                let plan = factory.step_plan(step);
                let selection = factory.verification_selection(step);
                let stage = run_agent_stage(
                    &binding,
                    plan,
                    &svc,
                    Some(&directories[0]),
                    Some(&cancellation),
                    None,
                    &mut factory,
                    async |dispatcher, wall, deadline, instruction, terminal, runtime, factory| {
                        assert_eq!(std::ptr::from_ref(&*factory), original_state);
                        factory
                            .run_initial(
                                step,
                                dispatcher,
                                wall,
                                deadline,
                                instruction,
                                terminal,
                                runtime,
                            )
                            .await
                    },
                    async |factory, capture| {
                        assert_eq!(std::ptr::from_ref(&*factory), original_state);
                        if !case.host_timeout() {
                            assert_eq!(events.borrow().last().map(String::as_str), Some("initial"));
                        }
                        factory.capture_quiesced(step, None, capture).await
                    },
                    selection,
                )
                .await;
                let record = match stage {
                    AgentStage::Frozen(frozen) => {
                        assert!(matches!(
                            case,
                            Case::Shared | Case::Timeout | Case::DisabledTimeout
                        ));
                        assert!(!frozen.record().artifacts.is_empty());
                        assert_eq!(
                            frozen.record().patch.is_some(),
                            frozen.record().base_tree.is_some()
                        );
                        frozen.close_unverified().await
                    }
                    AgentStage::Terminal(record) => {
                        assert!(record.artifacts.is_empty());
                        assert!(record.patch.is_none());
                        if matches!(
                            case,
                            Case::CaptureCancelled
                                | Case::CancelledBeforeCapture
                                | Case::CancelledBeforeCaptureReject
                        ) {
                            assert!(matches!(record.verification, VerifyRecord::NotRun { .. }));
                        } else {
                            let VerifyRecord::Failed(failure) = &record.verification else {
                                panic!("unexpected test case")
                            };
                            assert_eq!(
                                failure.stage,
                                if matches!(
                                    case,
                                    Case::CaptureHardFailure
                                        | Case::CancelledExecutionFailure
                                        | Case::CancelledExecutionFailureCaptureRejected
                                ) {
                                    TrialStage::Agent
                                } else {
                                    TrialStage::Freeze
                                }
                            );
                            if matches!(
                                case,
                                Case::CancelledExecutionFailure
                                    | Case::CancelledExecutionFailureCaptureRejected
                            ) {
                                assert_eq!(
                                    failure.reason,
                                    EvalExecutionError::Cancelled.to_string()
                                );
                                assert!(failure.admission.is_none());
                            } else if case != Case::CaptureHardFailure {
                                assert_eq!(failure.reason, "fixture quiesced capture rejected");
                                assert_eq!(failure.admission, Some(AdmissionFailure::Refused));
                            }
                        }
                        *record
                    }
                };
                assert_eq!(state.live_containers(), 0);
                assert!(record.teardown_errors.is_empty());
                assert_eq!(
                    record.secondary_stage_failures,
                    if matches!(
                        case,
                        Case::CancelledBeforeCaptureReject
                            | Case::CancelledExecutionFailureCaptureRejected
                    ) {
                        vec![StageFailure {
                            stage: TrialStage::Freeze,
                            reason: "fixture quiesced capture rejected".into(),
                            admission: Some(AdmissionFailure::Refused),
                        }]
                    } else {
                        Vec::new()
                    }
                );
                assert_eq!(
                    events
                        .borrow()
                        .iter()
                        .filter(|event| event.starts_with("quiesced:"))
                        .count(),
                    1
                );
                if case.host_timeout() || case.ordinary_failure() {
                    assert!(record.agent.is_none());
                    assert_eq!(
                        record.agent_failure.as_ref().unwrap().kind,
                        if case.host_timeout() {
                            OrdinaryAgentFailureKind::Timeout
                        } else {
                            OrdinaryAgentFailureKind::OrdinaryExit
                        }
                    );
                } else {
                    assert!(record.agent_failure.is_none());
                    assert_eq!(
                        record.agent.is_some(),
                        !matches!(
                            case,
                            Case::CaptureHardFailure
                                | Case::CancelledExecutionFailure
                                | Case::CancelledExecutionFailureCaptureRejected
                        )
                    );
                    if matches!(
                        case,
                        Case::CancelledBeforeCapture | Case::CancelledBeforeCaptureReject
                    ) {
                        let mut returned = outcome();
                        returned.stop = case.first_stop();
                        assert_eq!(record.agent, Some(returned));
                    }
                }
                assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                worker.close().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn composed_host_timeout_preserves_absence_and_actual_verifier_results() {
    tokio::task::LocalSet::new()
        .run_until(Box::pin(async {
            for case in [
                Case::Fresh,
                Case::Timeout,
                Case::DisabledTimeout,
                Case::TimeoutNoReward,
                Case::TimeoutEmptyReward,
                Case::Untimed,
                Case::DisabledLimit,
                Case::CaptureRejectedFirst,
                Case::CaptureRejectedSecond,
                Case::CaptureRejectedSecondFinishFailed,
                Case::FinishFailedSecond,
                Case::CaptureRejectedOrdinary,
                Case::CaptureRejectedTimeout,
                Case::CaptureCancelled,
                Case::CaptureHardFailure,
                Case::CancelledBeforeCapture,
                Case::CancelledExecutionFailure,
            ] {
                let root = tempfile::tempdir().unwrap();
                let source = source(&root, case);
                let imported = HarborImporter::new(&NativeSourceAcquirer)
                    .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                    .unwrap();
                let live = imported.package.live_execution_plan().unwrap();
                let member = TaskSourceIdentity::from_package(&imported, "networks");
                let original = OriginalHarborTask::materialize(imported).unwrap();
                let bindings = VecDeque::from([
                    original.bind_step(member.clone(), 0, None).unwrap(),
                    original.bind_step(member, 1, None).unwrap(),
                ]);
                if case == Case::DisabledLimit {
                    assert!(live.steps()[0].min_reward().is_some());
                }
                let faults = match case {
                    Case::TimeoutNoReward => vec![FakeFault {
                        task: "networks".into(),
                        op: FakeOperation::VerifierNoReward,
                        times: 1,
                    }],
                    Case::TimeoutEmptyReward => vec![FakeFault {
                        task: "networks".into(),
                        op: FakeOperation::VerifierEmptyReward,
                        times: 1,
                    }],
                    _ => Vec::new(),
                };
                let state = FakeContainerState::new(FakeScript {
                    faults,
                    ..Default::default()
                });
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let budgets = ready_budgets();
                let mut svc = worker.services(&clock);
                svc.budgets = Some(&budgets);
                let trial = TrialKey {
                    repetition: RepetitionKey {
                        endpoint_profile_id: "profile".into(),
                        task_id: "networks".into(),
                        repetition_index: 0,
                    },
                    trial_index: 0,
                };
                let directory = root.path().join(trial.directory().as_str());
                let directories: Vec<_> = (0..2)
                    .map(|ordinal| {
                        let path = directory.join(format!("step-{ordinal}"));
                        std::fs::create_dir_all(&path).unwrap();
                        File::open(path).unwrap()
                    })
                    .collect();
                let events = RefCell::new(Vec::new());
                let initial_runtime = RefCell::new(None);
                let factory = Factory {
                    case,
                    state: &state,
                    clock: &clock,
                    cancellation: None,
                    events: &events,
                    directories: &directories,
                    initial_runtime: &initial_runtime,
                };
                let cancellation = CancelLatch::new();
                let factory = Factory {
                    cancellation: Some(&cancellation),
                    ..factory
                };
                let mut driver =
                    LifecycleStepDriver::new(&svc, Some(&cancellation), None, bindings, factory);
                let mut freeze = DiskFreeze {
                    svc: &svc,
                    io_cancellation: &cancellation,
                    directories: &directories,
                    cancellation: None,
                };
                let mut publisher = DiskWitness(&directories);
                let mut sink = DiskSink {
                    directories: &directories,
                    events: &events,
                    fail_closure: None,
                };
                let execution = execute_step_program(
                    &live,
                    &trial,
                    "fixture-plan",
                    ArtifactDigest::from_bytes(b"fixture-verifier"),
                    &mut driver,
                    &mut freeze,
                    &mut publisher,
                    &mut sink,
                );
                eprintln!(
                    "{case:?}: original step-program future bytes {}",
                    std::mem::size_of_val(&execution)
                );
                let result = execution.await;
                if matches!(
                    case,
                    Case::CaptureRejectedFirst
                        | Case::CaptureRejectedSecond
                        | Case::CaptureRejectedSecondFinishFailed
                        | Case::FinishFailedSecond
                        | Case::CaptureRejectedOrdinary
                        | Case::CaptureRejectedTimeout
                        | Case::CaptureCancelled
                        | Case::CaptureHardFailure
                        | Case::CancelledBeforeCapture
                        | Case::CancelledExecutionFailure
                ) {
                    let successor_failure = matches!(
                        case,
                        Case::CaptureRejectedSecond
                            | Case::CaptureRejectedSecondFinishFailed
                            | Case::FinishFailedSecond
                    );
                    let record =
                        if matches!(case, Case::CaptureCancelled | Case::CancelledBeforeCapture) {
                            let outcome = result.unwrap();
                            assert_eq!(outcome.steps.len(), 1);
                            assert!(outcome.reward.is_none());
                            assert!(matches!(
                                outcome.steps[0].verification,
                                VerifyRecord::NotRun { .. }
                            ));
                            outcome.steps.into_iter().next().unwrap()
                        } else {
                            let Err(StepProgramError::Step {
                                step,
                                stage,
                                record,
                                ..
                            }) = result
                            else {
                                panic!("{case:?}: quiesced failure was not retained")
                            };
                            assert_eq!(step.ordinal, u32::from(successor_failure));
                            assert_eq!(
                                stage,
                                if matches!(
                                    case,
                                    Case::CaptureHardFailure
                                        | Case::FinishFailedSecond
                                        | Case::CancelledExecutionFailure
                                ) {
                                    TrialStage::Agent
                                } else {
                                    TrialStage::Freeze
                                }
                            );
                            if case != Case::CaptureHardFailure {
                                let VerifyRecord::Failed(failure) = &record.verification else {
                                    panic!("unexpected test case")
                                };
                                if case == Case::CancelledExecutionFailure {
                                    assert_eq!(
                                        failure.reason,
                                        EvalExecutionError::Cancelled.to_string()
                                    );
                                    assert!(failure.admission.is_none());
                                } else if case == Case::FinishFailedSecond {
                                    assert_eq!(
                                        failure.reason,
                                        "fixture successor artifact publication failed"
                                    );
                                    assert!(failure.admission.is_none());
                                } else {
                                    assert_eq!(failure.reason, "fixture quiesced capture rejected");
                                    assert_eq!(failure.admission, Some(AdmissionFailure::Refused));
                                }
                            }
                            *record
                        };
                    assert_eq!(state.live_containers(), 0);
                    assert_eq!(
                        record.artifacts.is_empty(),
                        case != Case::FinishFailedSecond
                    );
                    assert_eq!(record.patch.is_some(), record.base_tree.is_some());
                    assert!(record.teardown_errors.is_empty());
                    if case == Case::CaptureRejectedSecondFinishFailed {
                        assert_eq!(
                            record.secondary_stage_failures,
                            vec![StageFailure {
                                stage: TrialStage::Agent,
                                reason: "fixture successor artifact publication failed".into(),
                                admission: None,
                            }]
                        );
                    } else {
                        assert!(record.secondary_stage_failures.is_empty());
                    }
                    let sandbox = SandboxConfig {
                        extra_docker_compose: Vec::new(),
                        force_build: false,
                        verify: VerifyMode::Authored,
                        verifier_egress: VerifierEgress::None,
                        image_ledger: None,
                        image: None,
                        workdir: None,
                        backend: Default::default(),
                        kubernetes: None,
                        source_cache: None,
                        offline_images: None,
                    };
                    let fields = crate::runs::trial::harbor_run::harbor_trial_fields(
                        &sandbox,
                        plan(VerifyMode::Authored).networks,
                        &record,
                        0,
                    )
                    .unwrap();
                    let raw = serde_json::to_vec(&fields).unwrap();
                    let retained: serde_json::Value = serde_json::from_slice(&raw).unwrap();
                    assert_eq!(retained["teardown_errors"], serde_json::json!([]));
                    assert_eq!(
                        retained["verification"],
                        serde_json::json!(record.verification)
                    );
                    if case == Case::CaptureRejectedSecondFinishFailed {
                        assert_eq!(
                            retained["secondary_stage_failures"],
                            serde_json::json!(record.secondary_stage_failures)
                        );
                    } else {
                        assert!(retained.get("secondary_stage_failures").is_none());
                    }
                    if case == Case::CaptureRejectedTimeout {
                        assert!(record.agent.is_none());
                        assert_eq!(
                            record.agent_failure.as_ref().unwrap().kind,
                            OrdinaryAgentFailureKind::Timeout
                        );
                    } else if case == Case::CaptureRejectedOrdinary {
                        assert!(record.agent.is_none());
                        assert_eq!(
                            record.agent_failure.as_ref().unwrap().kind,
                            OrdinaryAgentFailureKind::OrdinaryExit
                        );
                    } else {
                        assert!(record.agent_failure.is_none());
                        assert_eq!(
                            record.agent.is_some(),
                            !matches!(
                                case,
                                Case::CaptureHardFailure | Case::CancelledExecutionFailure
                            )
                        );
                    }
                    if successor_failure {
                        assert!(directory.join("step-0/seal.json").is_file());
                        assert!(directory.join("step-0/witness.json").is_file());
                        assert!(directory.join("step-0/closure.json").is_file());
                        assert!(!directory.join("step-1/seal.json").exists());
                    } else {
                        assert!(!directory.join("step-0/seal.json").exists());
                        assert!(!events.borrow().iter().any(|event| event == "prepare"));
                        assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                    }
                    assert_eq!(
                        events
                            .borrow()
                            .iter()
                            .filter(|event| event.starts_with("quiesced:"))
                            .count(),
                        if successor_failure { 2 } else { 1 }
                    );
                    worker.close().await;
                    continue;
                }
                let outcome = result.unwrap();
                let stopped = matches!(case, Case::DisabledTimeout | Case::TimeoutNoReward);
                assert_eq!(outcome.steps.len(), if stopped { 1 } else { 2 }, "{case:?}");
                let first = &outcome.steps[0];
                if case.host_timeout() {
                    assert!(
                        first.agent.is_none(),
                        "{case:?}: callback never returned measurements"
                    );
                    let failure = first.agent_failure.as_ref().unwrap();
                    assert_eq!(failure.kind, OrdinaryAgentFailureKind::Timeout);
                    assert_eq!(failure.failure.stage, TrialStage::Agent);
                    assert!(failure.failure.admission.is_none());
                    assert!(!events.borrow().iter().any(|event| event == "initial"));
                } else {
                    assert!(first.agent_failure.is_none());
                    assert!(first.agent.is_some());
                    if case == Case::DisabledLimit {
                        assert_eq!(first.agent.as_ref().unwrap().stop, case.first_stop());
                    }
                }
                match case {
                    Case::Timeout => assert_eq!(first.reward(), Some(0.0)),
                    Case::TimeoutEmptyReward => assert!(matches!(&first.verification,
                    VerifyRecord::Verified { metrics, .. } if metrics.is_empty())),
                    Case::TimeoutNoReward => {
                        assert!(matches!(first.verification, VerifyRecord::NoReward { .. }))
                    }
                    Case::DisabledTimeout | Case::DisabledLimit => {
                        assert!(matches!(first.verification, VerifyRecord::NotRun { .. }))
                    }
                    Case::Untimed | Case::Fresh => assert_eq!(first.reward(), Some(1.0)),
                    _ => panic!("unexpected test case"),
                }
                assert_eq!(
                    outcome
                        .reward
                        .as_ref()
                        .and_then(|reward| reward.metrics.get("reward").copied()),
                    match case {
                        Case::Timeout | Case::TimeoutEmptyReward => Some(0.5),
                        Case::Untimed | Case::Fresh => Some(1.0),
                        _ => None,
                    }
                );
                if case == Case::Fresh {
                    assert!(!outcome.steps[0].patch.as_ref().unwrap().bytes.is_empty());
                    assert!(
                        outcome.steps[1].patch.as_ref().unwrap().bytes.is_empty(),
                        "D2 is genuinely empty despite inherited answer/setup state"
                    );
                    assert_ne!(outcome.steps[0].base_tree, outcome.steps[1].base_tree);
                    assert!(
                        outcome
                            .steps
                            .iter()
                            .all(|record| record.verification_authority
                                == Some(VerificationAuthority::FrozenPatch)
                                && record.fresh_replay.is_some()
                                && record.reward() == Some(1.0))
                    );
                    let log = state.log();
                    assert_eq!(
                        log.iter()
                            .filter(|entry| *entry == "step-setup:networks")
                            .count(),
                        1,
                        "authored nonidempotent setup must not rerun in graders"
                    );
                    let original = initial_runtime
                        .borrow()
                        .as_ref()
                        .unwrap()
                        .identity()
                        .resource;
                    let captures = format!("fresh-baseline-captured:networks:{original}:/work");
                    assert_eq!(log.iter().filter(|entry| **entry == captures).count(), 2);
                    let restored: std::collections::BTreeSet<_> = log
                        .iter()
                        .filter_map(|entry| entry.strip_prefix("fresh-baseline-restored:networks:"))
                        .collect();
                    assert_eq!(
                        restored.len(),
                        2,
                        "independent graders have distinct actual resources"
                    );
                    assert!(!restored.contains(original.as_str()));
                    assert!(
                        log.iter()
                            .any(|entry| entry.starts_with("fresh-pack-installed:networks:"))
                    );
                }
                for (ordinal, record) in outcome.steps.iter().enumerate() {
                    let path = directory.join(format!("step-{ordinal}"));
                    let seal: StepSealRecord =
                        serde_json::from_slice(&std::fs::read(path.join("seal.json")).unwrap())
                            .unwrap();
                    assert_eq!(seal.step.ordinal, ordinal as u32);
                    assert_eq!(
                        reload_raw_artifacts_at(&directories[ordinal], &seal.input_seal)
                            .unwrap()
                            .len(),
                        record.artifacts.len()
                    );
                    let witness: serde_json::Value =
                        serde_json::from_slice(&std::fs::read(path.join("witness.json")).unwrap())
                            .unwrap();
                    assert_eq!(witness["agent_returned"], record.agent.is_some());
                    assert_eq!(
                        witness["agent_failure"],
                        serde_json::to_value(&record.agent_failure).unwrap()
                    );
                    let closure: StepClosureRecord =
                        serde_json::from_slice(&std::fs::read(path.join("closure.json")).unwrap())
                            .unwrap();
                    assert!(root.path().join(closure.record.as_str()).is_file());
                    if ordinal == 1 {
                        assert!(record.agent_failure.is_none());
                    }
                }
                if stopped {
                    assert!(!events.borrow().iter().any(|event| event == "prepare"));
                    assert!(!directory.join("step-1/seal.json").exists());
                } else {
                    let events = events.borrow();
                    let closed = events.iter().position(|event| event == "closed:0").unwrap();
                    let prepared = events.iter().position(|event| event == "prepare").unwrap();
                    assert!(closed < prepared);
                }
                assert_eq!(state.live_containers(), 0, "{case:?}");
                assert!(
                    outcome
                        .steps
                        .iter()
                        .all(|record| record.teardown_errors.is_empty())
                );
                worker.close().await;
            }
        }))
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn real_driver_shared_separate_disabled_and_failure_controls() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for case in [
                Case::Shared,
                Case::Separate,
                Case::Disabled,
                Case::DisabledLimit,
                Case::DisabledRefused,
                Case::RefusedGraded,
                Case::MissingReward,
                Case::InvalidReward,
                Case::WrongSeal,
                Case::WrongFinalSeal,
                Case::MissingCustody,
                Case::OrdinaryGraded,
                Case::DisabledOrdinary,
                Case::OrdinaryMissingReward,
                Case::PhaseRejectedShared,
                Case::PhaseRejectedSeparate,
                Case::PhaseRejectedDisabled,
                Case::PhaseRejectedOrdinary,
            ] {
                let root = tempfile::tempdir().unwrap();
                let source = source(&root, case);
                let imported = HarborImporter::new(&NativeSourceAcquirer)
                    .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                    .unwrap();
                let live = imported.package.live_execution_plan().unwrap();
                let member = TaskSourceIdentity::from_package(&imported, "networks");
                let original = OriginalHarborTask::materialize(imported).unwrap();
                let mut bindings = VecDeque::from([
                    original.bind_step(member.clone(), 0, None).unwrap(),
                    original.bind_step(member, 1, None).unwrap(),
                ]);
                let faults = match case {
                    Case::MissingReward | Case::OrdinaryMissingReward => vec![FakeFault {
                        task: "networks".into(),
                        op: FakeOperation::VerifierNoReward,
                        times: 1,
                    }],
                    Case::InvalidReward => vec![FakeFault {
                        task: "networks".into(),
                        op: FakeOperation::VerifierInvalidReward,
                        times: 1,
                    }],
                    _ => Vec::new(),
                };
                let state = FakeContainerState::new(FakeScript {
                    faults,
                    ..FakeScript::default()
                });
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let verifiers = tokio::sync::Semaphore::new(1);
                let mut svc = worker.services(&clock);
                svc.verifiers = Some(&verifiers);
                svc.persistence_secrets = Some(PersistenceSecrets::new(SecretValues::new([
                    "fixture-private".into(),
                ])));
                if case.separate() && !case.disabled() {
                    let runtime = svc.image_runtime.as_deref().unwrap();
                    crate::execution::task_image::build_bound_task_image(
                        runtime,
                        &source.join("tests"),
                        "grader:fixture",
                        "none",
                        &bindings[0].manifest.source_digest,
                        None,
                    )
                    .unwrap();
                    for binding in &mut bindings {
                        crate::execution::task::image::workdir::resolve(binding, Some(runtime))
                            .unwrap();
                    }
                }
                let directories: Vec<File> = (0..2)
                    .map(|ordinal| {
                        let path = root.path().join(format!("step-{ordinal}"));
                        std::fs::create_dir(&path).unwrap();
                        File::open(path).unwrap()
                    })
                    .collect();
                let events = RefCell::new(Vec::new());
                let initial_runtime = RefCell::new(None);
                let factory = Factory {
                    case,
                    state: &state,
                    clock: &clock,
                    cancellation: None,
                    events: &events,
                    directories: &directories,
                    initial_runtime: &initial_runtime,
                };
                let mut driver = LifecycleStepDriver::new(&svc, None, None, bindings, factory);
                driver.admit_program(&live).unwrap();
                let mut wrong_plan = live.clone();
                wrong_plan.steps.swap(0, 1);
                assert!(driver.admit_program(&wrong_plan).is_err());
                assert!(
                    state
                        .log()
                        .iter()
                        .all(|entry| !entry.starts_with("create:"))
                );
                let mut records = Vec::new();
                for (ordinal, step) in live.steps().iter().enumerate() {
                    let StepFreeze::Frozen(record) = driver.freeze_step(step).await else {
                        panic!("{case:?} did not freeze step {ordinal}")
                    };
                    let key = StepKey {
                        attempt: TrialKey {
                            repetition: RepetitionKey {
                                endpoint_profile_id: "fixture".into(),
                                task_id: "lifecycle-driver".into(),
                                repetition_index: 0,
                            },
                            trial_index: 0,
                        },
                        plan_digest: "actual-lifecycle-driver-fixture".into(),
                        ordinal: ordinal as u32,
                    };
                    let mut seal = crate::runs::trial::fresh_replay::persist_step_inputs_at(
                        &svc,
                        None,
                        &directories[ordinal],
                        &key,
                        &record,
                    )
                    .await
                    .unwrap();
                    if case == Case::WrongSeal || (case == Case::WrongFinalSeal && ordinal == 1) {
                        seal.artifacts.descriptor.sha256[0] ^= 1;
                    }
                    events.borrow_mut().push(format!("sealed:{}", step.name()));
                    let result = driver.verify_step(step, &key, &seal).await;
                    let admissible = result.successor_admissible;
                    assert_eq!(result.is_clean_disabled, case.disabled() && admissible);
                    records.push(result.record);
                    if !admissible {
                        assert_eq!(
                            state.live_containers(),
                            0,
                            "{case:?}: failed verification closes before final settlement"
                        );
                        break;
                    }
                }
                let final_record = driver.close_final_step().await;
                assert_eq!(state.live_containers(), 0, "{case:?}");
                assert!(final_record.teardown_errors.is_empty(), "{case:?}");
                if case.phase_rejected()
                    || matches!(
                        case,
                        Case::MissingReward
                            | Case::OrdinaryMissingReward
                            | Case::InvalidReward
                            | Case::DisabledOrdinary
                            | Case::WrongSeal
                            | Case::MissingCustody
                    )
                {
                    assert_eq!(records.len(), 1, "{case:?}");
                    assert_eq!(records[0].reward(), None, "{case:?}");
                    assert!(!events.borrow().iter().any(|event| event == "prepare"));
                } else {
                    assert_eq!(records.len(), 2, "{case:?}");
                    let sequence: Vec<_> = events
                        .borrow()
                        .iter()
                        .filter(|event| {
                            ["publish", "prepare", "run", "finish"].contains(&event.as_str())
                        })
                        .cloned()
                        .collect();
                    assert_eq!(
                        sequence,
                        ["publish", "prepare", "run", "finish"],
                        "{case:?}"
                    );
                }
                if case.disabled() && !case.phase_rejected() {
                    assert!(records.iter().all(|record| matches!(
                        record.verification,
                        VerifyRecord::NotRun { .. }
                    ) && record.reward().is_none()
                        && record.verification_authority.is_none()
                        && record.selected_verifier_image_id.is_none()));
                    assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                    assert_eq!(
                        events
                            .borrow()
                            .iter()
                            .filter(|event| event.starts_with("custody:"))
                            .count(),
                        1,
                        "only the original initial Agent custody was acquired; no verifier custody"
                    );
                } else if !case.phase_rejected()
                    && !matches!(
                        case,
                        Case::MissingReward
                            | Case::OrdinaryMissingReward
                            | Case::InvalidReward
                            | Case::WrongSeal
                            | Case::WrongFinalSeal
                            | Case::MissingCustody
                    )
                {
                    assert!(
                        records.iter().all(|record| record.reward() == Some(1.0)),
                        "{case:?}: {:?}",
                        records
                            .iter()
                            .map(|record| &record.verification)
                            .collect::<Vec<_>>()
                    );
                }
                if case == Case::Separate {
                    assert!(events.borrow().iter().any(|event| event == "agent-closed"));
                    assert_eq!(
                        state
                            .log()
                            .iter()
                            .filter(|entry| entry.starts_with("create:"))
                            .count(),
                        3
                    );
                } else {
                    assert_eq!(
                        state
                            .log()
                            .iter()
                            .filter(|entry| entry.starts_with("create:"))
                            .count(),
                        if case == Case::WrongFinalSeal { 2 } else { 1 },
                        "{case:?}"
                    );
                }
                if case.phase_rejected() {
                    let VerifyRecord::Failed(failure) = &records[0].verification else {
                        panic!("{case:?}: hard capture phase failure was downgraded")
                    };
                    assert_eq!(failure.stage, TrialStage::Verify);
                    assert_eq!(failure.admission, Some(AdmissionFailure::Refused));
                    assert_eq!(failure.reason, "fixture original capture phase rejected");
                    assert_eq!(final_record.verification, records[0].verification);
                    assert_eq!(final_record.agent_failure, records[0].agent_failure);
                    assert!(!records[0].artifacts.is_empty());
                    assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                    assert_eq!(
                        events
                            .borrow()
                            .iter()
                            .filter(|event| event.starts_with("custody:"))
                            .count(),
                        1,
                        "only initial Agent custody; no verifier custody after phase rejection"
                    );
                    assert!(!events.borrow().iter().any(|event| event == "agent-closed"));
                }
                assert_eq!(
                    events
                        .borrow()
                        .iter()
                        .filter(|event| event.starts_with("phase-check:"))
                        .count(),
                    records.len(),
                    "{case:?}: every sealed step checks its original capture phase"
                );
                if matches!(
                    case,
                    Case::WrongSeal | Case::WrongFinalSeal | Case::MissingCustody
                ) {
                    assert!(matches!(
                        records.last().unwrap().verification,
                        VerifyRecord::Failed(_)
                    ));
                    assert_eq!(records.last().unwrap().reward(), None);
                    assert!(!events.borrow().iter().any(|event| event == "agent-closed"));
                }
                if case.ordinary_failure() {
                    let failure = records[0].agent_failure.as_ref().unwrap();
                    assert_eq!(failure.kind, OrdinaryAgentFailureKind::OrdinaryExit);
                    assert_eq!(failure.failure.stage, TrialStage::Agent);
                    assert!(failure.failure.admission.is_none());
                    assert!(!failure.failure.reason.contains("fixture-private"));
                    assert!(failure.failure.reason.chars().count() <= 4096);
                    assert!(
                        records[0].agent.is_none(),
                        "no native outcome may be invented"
                    );
                    let sandbox = SandboxConfig {
                        extra_docker_compose: Vec::new(),
                        force_build: false,
                        verify: VerifyMode::Authored,
                        verifier_egress: VerifierEgress::None,
                        image_ledger: None,
                        image: None,
                        workdir: None,
                        backend: Default::default(),
                        kubernetes: None,
                        source_cache: None,
                        offline_images: None,
                    };
                    let fields = harbor_trial_fields(
                        &sandbox,
                        plan(VerifyMode::Authored).networks,
                        &records[0],
                        0,
                    )
                    .unwrap();
                    let retained: OrdinaryAgentFailure =
                        serde_json::from_value(fields["agent_failure"].clone()).unwrap();
                    assert_eq!(&retained, failure);
                    assert_eq!(
                        fields["reward"],
                        serde_json::to_value(records[0].reward()).unwrap()
                    );
                } else {
                    assert!(records.iter().all(|record| record.agent_failure.is_none()));
                }
                assert_eq!(verifiers.available_permits(), 1);
                if matches!(case, Case::RefusedGraded | Case::DisabledRefused) {
                    assert_eq!(records[0].agent.as_ref().unwrap().stop, case.first_stop());
                }
                worker.close().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn ordinary_failure_cannot_downgrade_admission_or_hard_stop() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for case in 0..3 {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let svc = worker.services(&clock);
                let stage = run_agent_stage(
                    &task,
                    plan(VerifyMode::Authored),
                    &svc,
                    None,
                    None,
                    None,
                    &mut (),
                    async |_, _, _, _, _, _runtime, _state| AgentPhaseOutcome::OrdinaryFailure {
                        failure: OrdinaryAgentFailure {
                            kind: OrdinaryAgentFailureKind::Other,
                            failure: StageFailure {
                                stage: if case == 0 {
                                    TrialStage::Provision
                                } else {
                                    TrialStage::Agent
                                },
                                reason: "invalid ordinary-failure provenance".into(),
                                admission: if case == 1 {
                                    Some(AdmissionFailure::Refused)
                                } else {
                                    None
                                },
                            },
                        },
                        outcome: if case == 2 {
                            Some(Box::new(AgentOutcome {
                                stop: AgentStopReason::SandboxLost,
                                ..outcome()
                            }))
                        } else {
                            None
                        },
                    },
                    async |_, _| Ok(()),
                    StepVerificationSelection::Enabled,
                )
                .await;
                let AgentStage::Terminal(record) = stage else {
                    panic!("invalid ordinary fact downgraded hard custody")
                };
                assert!(matches!(record.verification, VerifyRecord::Failed(_)));
                assert_eq!(record.reward(), None);
                assert_eq!(state.live_containers(), 0);
                assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                worker.close().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn enabled_frozen_trial_cannot_mint_disabled_continuation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let AgentStage::Frozen(frozen) = run_agent_stage(
                &task,
                plan(VerifyMode::Authored),
                &svc,
                None,
                None,
                None,
                &mut (),
                async |_, _, _, _, _, _runtime, _state| {
                    AgentPhaseOutcome::Session(Box::new(outcome()))
                },
                async |_, _| Ok(()),
                StepVerificationSelection::Enabled,
            )
            .await
            else {
                panic!("enabled task did not freeze")
            };
            assert!(frozen.skip_disabled_step().await.is_err());
            assert_eq!(state.live_containers(), 0);
            worker.close().await;
        })
        .await;
}

// UNEXECUTED: uses actual original bindings without launching provider effects.
#[test]
fn dense_original_admission_projects_once_after_validating_every_binding() {
    use crate::runs::trial::step_program::admit_program_bindings;
    let root = tempfile::tempdir().unwrap();
    let source = source(&root, Case::Shared);
    let original_manifest = std::fs::read_to_string(source.join("task.toml")).unwrap();
    let mut manifest = original_manifest
        .split("[[steps]]")
        .next()
        .unwrap()
        .to_owned();
    let count = 64;
    for ordinal in 0..count {
        let name = format!("step-{ordinal}");
        manifest.push_str(&format!("[[steps]]\nname = '{name}'\n"));
        let step = source.join("steps").join(&name);
        std::fs::create_dir_all(&step).unwrap();
        std::fs::write(
            step.join("instruction.md"),
            format!("instruction-{ordinal}"),
        )
        .unwrap();
    }
    std::fs::write(source.join("task.toml"), &manifest).unwrap();
    let import = || {
        HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(source.to_string_lossy()).unwrap())
            .unwrap()
    };
    let imported = import();
    let plan = imported.package.live_execution_plan().unwrap();
    let member = TaskSourceIdentity::from_package(&imported, "networks");
    let original = OriginalHarborTask::materialize(imported).unwrap();
    let bindings: VecDeque<_> = (0..count)
        .map(|ordinal| original.bind_step(member.clone(), ordinal, None).unwrap())
        .collect();
    let projections = std::cell::Cell::new(0);
    let project = |binding: &BoundHarborTask| {
        projections.set(projections.get() + 1);
        binding
            .imported()
            .and_then(|imported| imported.package.live_execution_plan().ok())
    };
    assert!(admit_program_bindings(&bindings, &plan, project).is_ok());
    assert_eq!(
        projections.get(),
        1,
        "one full original projection for every admitted ordinal"
    );

    let mut reordered_plan = plan.clone();
    reordered_plan.steps.swap(30, 31);
    projections.set(0);
    assert!(admit_program_bindings(&bindings, &reordered_plan, project).is_err());
    assert_eq!(projections.get(), 1);

    let mut reordered_bindings = bindings.clone();
    reordered_bindings.swap(30, 31);
    projections.set(0);
    assert!(admit_program_bindings(&reordered_bindings, &plan, project).is_err());
    assert_eq!(
        projections.get(),
        0,
        "invalid ordinal order fails before projection"
    );

    // Equal source bytes and names do not counterfeit the original Arc owner.
    let foreign_import = import();
    let foreign_member = TaskSourceIdentity::from_package(&foreign_import, "networks");
    let foreign = OriginalHarborTask::materialize(foreign_import).unwrap();
    let mut foreign_bindings = bindings.clone();
    foreign_bindings[31] = foreign.bind_step(foreign_member, 31, None).unwrap();
    projections.set(0);
    assert!(admit_program_bindings(&foreign_bindings, &plan, project).is_err());
    assert_eq!(
        projections.get(),
        0,
        "foreign source fails before projection"
    );

    // The original dense chain cannot admit a different same-length plan.
    std::fs::write(
        source.join("steps/step-31/instruction.md"),
        "foreign instruction",
    )
    .unwrap();
    let foreign_plan = import().package.live_execution_plan().unwrap();
    assert_ne!(foreign_plan, plan);
    projections.set(0);
    assert!(admit_program_bindings(&bindings, &foreign_plan, project).is_err());
    assert_eq!(projections.get(), 1);

    let mut missing = bindings.clone();
    missing.pop_back();
    projections.set(0);
    assert!(admit_program_bindings(&missing, &plan, project).is_err());
    assert_eq!(projections.get(), 0);
}

// UNEXECUTED: these controls need a live remote runtime to run.
// Publication writes/fsyncs actual observations; no no-op ACK grants continuation.
struct OracleDiskPublication<'a> {
    directories: &'a [File],
    events: &'a RefCell<Vec<String>>,
    state: &'a FakeContainerState,
    cancellation: Option<&'a CancelLatch>,
    cancel_on_agent_closed: bool,
}

#[async_trait::async_trait(?Send)]
impl OracleProgramPublication for OracleDiskPublication<'_> {
    async fn publish_completed(
        &mut self,
        _: &BenchmarkStepPlan,
        record: &TrialRecord,
        original: &OriginalHarborStep,
        identity: &OwnedTaskIdentity,
    ) -> Result<(), StageFailure> {
        let ordinal = original.ordinal();
        assert!(self.events.borrow().contains(&format!("closed:{ordinal}")));
        assert_eq!(self.state.live_containers(), 1);
        assert!(record.agent.is_none());
        write_step_record(
            &self.directories[ordinal],
            "oracle-predecessor.json",
            &serde_json::json!({
                "ordinal": ordinal, "generation": identity.generation,
                "reference_solution": record.reference_solution,
                "verification": record.verification,
            }),
        )
        .map_err(|_| StageFailure {
            stage: TrialStage::Freeze,
            reason: "fixture original Oracle predecessor publication failed".into(),
            admission: None,
        })?;
        if !self.cancel_on_agent_closed
            && let Some(cancellation) = self.cancellation
        {
            cancellation.fire(CancelSource::Operator);
        }
        Ok(())
    }

    async fn agent_closed(
        &mut self,
        _: &BenchmarkStepPlan,
        closed: ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), FreshVerifyPublicationError> {
        assert_eq!(self.state.live_containers(), 0);
        write_step_record(
            self.directories.last().unwrap(),
            "oracle-agent-closed.json",
            &serde_json::json!({
                "generation": closed.identity().generation,
                "reference_solution": closed.record().reference_solution,
            }),
        )
        .map_err(|_| FreshVerifyPublicationError)?;
        if self.cancel_on_agent_closed
            && let Some(cancellation) = self.cancellation
        {
            cancellation.fire(CancelSource::Operator);
        }
        Ok(())
    }
}

#[test]
fn oracle_program_runs_actual_selected_reference_work_in_original_shared_environment() {
    // The lifecycle program futures exceed the default test-thread stack; run
    // the body on a dedicated large-stack thread.
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async {
    tokio::task::LocalSet::new()
        .run_until(Box::pin(async {
            for case in [
                "shared",
                "initial-held-replaced",
                "separate",
                "nonzero",
                "missing",
                "not-directory",
                "fallback",
                "mean",
                "final",
                "gate",
                "single",
                "single-ordinary",
                "transition-policy",
                "short-500ms",
                "short-1s",
                "short-15s",
                "short-before-boundary",
                "short-boundary",
                "short-after-boundary",
                "zero",
                "cancel-before",
                "cancel-solve",
                "cancel-frozen",
                "cancel-after-closure",
                "cancel-final-publication",
                "provision",
                "solve-error",
                "closure-error",
            ] {
                let root = tempfile::tempdir().unwrap();
                let source = source(
                    &root,
                    if matches!(case, "separate" | "cancel-final-publication") {
                        Case::Separate
                    } else {
                        Case::Shared
                    },
                );
                let mut manifest = std::fs::read_to_string(source.join("task.toml")).unwrap();
                if matches!(case, "single" | "single-ordinary") {
                    manifest = manifest.replace("[[steps]]\nname = 'two'\n", "");
                    manifest
                        .push_str("[steps.healthcheck]\ncommand = 'test -f /work/setup-one.txt'\n");
                    std::fs::create_dir_all(source.join("steps/one/workdir")).unwrap();
                    std::fs::write(
                        source.join("steps/one/workdir/setup.sh"),
                        "write /work/setup-one.txt ready\n",
                    )
                    .unwrap();
                }
                if case == "final" {
                    manifest = manifest.replace(
                        "multi_step_reward_strategy = 'mean'",
                        "multi_step_reward_strategy = 'final'",
                    );
                }
                if case == "gate" {
                    manifest = manifest.replace("name = 'one'", "name = 'one'\nmin_reward = 2.0");
                }
                std::fs::write(source.join("task.toml"), manifest).unwrap();
                // Reference scripts use absolute workspace keys, unlike the
                // ordinary Agent fixture's relative write/expect pairing.
                std::fs::write(
                    source.join("tests/fake-expect.json"),
                    r#"{"/work/answer.txt":"42"}"#,
                )
                .unwrap();
                for directory in ["solution", "steps/one/solution", "steps/two/tests"] {
                    std::fs::create_dir_all(source.join(directory)).unwrap();
                }
                // The second solution does not write answer.txt: its grade requires
                // the first solution's actual mutation in the retained environment.
                std::fs::write(
                    source.join("solution/solve.sh"),
                    "write /work/marker.txt 43\n",
                )
                .unwrap();
                std::fs::write(
                    source.join("steps/one/solution/solve.sh"),
                    "# private-lower-reference-source\nwrite /work/answer.txt 42\n",
                )
                .unwrap();
                if case == "not-directory" {
                    std::fs::write(source.join("steps/two/solution"), "not a directory").unwrap();
                } else if case != "fallback" {
                    std::fs::create_dir_all(source.join("steps/two/solution")).unwrap();
                    if case != "missing" {
                        let exit = if case == "nonzero" { "exit 17\n" } else { "" };
                        std::fs::write(
                            source.join("steps/two/solution/solve.sh"),
                            format!("write /work/marker.txt 43\n{exit}"),
                        )
                        .unwrap();
                    }
                }
                std::fs::write(source.join("steps/two/tests/test.sh"), "exit 0\n").unwrap();
                let marker = if matches!(case, "mean" | "final") {
                    "99"
                } else {
                    "43"
                };
                std::fs::write(
                    source.join("steps/two/tests/fake-expect.json"),
                    serde_json::to_vec(
                        &serde_json::json!({"/work/answer.txt":"42", "/work/marker.txt": marker}),
                    )
                    .unwrap(),
                )
                .unwrap();
                let imported = HarborImporter::new(&NativeSourceAcquirer)
                    .import(&HarborSource::local(source.to_string_lossy()).unwrap())
                    .unwrap();
                let count = imported.package.execution_plan().steps().len();
                let config = serde_json::from_value(serde_json::json!({
                "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"fixture"},
                "agent":{"kind":"native","preset":"echo"}
            })).unwrap();
                let environments: Vec<_> = (0..count)
                    .map(|ordinal| {
                        crate::execution::task::environment::prepare_task_environment(
                            &imported,
                            ordinal,
                            &config,
                            |_| None,
                        )
                        .unwrap()
                    })
                    .collect();
                let member = TaskSourceIdentity::from_package(&imported, "networks");
                let original = OriginalHarborTask::materialize(imported).unwrap();
                let mut bindings: Vec<_> = environments
                    .into_iter()
                    .enumerate()
                    .map(|(ordinal, environment)| {
                        let mut binding =
                            original.bind_step(member.clone(), ordinal, None).unwrap();
                        binding.install_task_environment(environment).unwrap();
                        binding
                    })
                    .collect();
                let faults = if matches!(case, "provision" | "solve-error") {
                    vec![FakeFault {
                        task: "networks".into(),
                        op: if case == "provision" {
                            FakeOperation::AdmissionRefused
                        } else {
                            FakeOperation::AgentCommand
                        },
                        times: 1,
                    }]
                } else {
                    Vec::new()
                };
                let state = FakeContainerState::new(FakeScript {
                    faults,
                    ..Default::default()
                });
                // Hold execution/allowance time fixed while framed I/O runs.
                // Separate explicitly driven controls prove budget expiry.
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let budgets = ready_budgets();
                let mut svc = worker.services(&clock);
                svc.budgets = Some(&budgets);
                let trial = TrialKey {
                    repetition: RepetitionKey { endpoint_profile_id: "profile".into(),
                    task_id: "networks".into(),
                    repetition_index: 0, },
                    trial_index: 0,
                };
                let directory = root.path().join(trial.directory().as_str());
                let directories: Vec<_> = (0..count)
                    .map(|ordinal| {
                        let path = directory.join(format!("step-{ordinal}"));
                        std::fs::create_dir_all(&path).unwrap();
                        File::open(path).unwrap()
                    })
                    .collect();
                if case == "initial-held-replaced" {
                    std::fs::rename(directory.join("step-0"), directory.join("held-original-step-0")).unwrap();
                    std::fs::create_dir(directory.join("step-0")).unwrap();
                    std::fs::write(directory.join("step-0/foreign"), b"untouched").unwrap();
                }
                if matches!(case, "separate" | "cancel-final-publication") {
                    let runtime = svc.image_runtime.as_deref().unwrap();
                    crate::execution::task_image::build_bound_task_image(
                        runtime,
                        &source.join("tests"),
                        "grader:fixture",
                        "none",
                        &bindings[0].manifest.source_digest,
                        None,
                    )
                    .unwrap();
                    for binding in &mut bindings {
                        crate::execution::task::image::workdir::resolve(binding, Some(runtime)).unwrap();
                    }
                }
                let task = BoundHarborTask::from_prepared_bindings(bindings).unwrap();
                assert_eq!(task.prepared_program().is_some(), count > 1);
                let execution = crate::model::wire::task::runtime::TrialExecutionContext { profile: trial.repetition.endpoint_profile_id.clone(),
                task: trial.repetition.task_id.clone(),
                repetition_index: 0,
                trial: 0,
                generation: 0, };
                svc.execution = Some(&execution);
                svc.custody_directory = Some(if case == "initial-held-replaced" { directory.join("step-0") } else { directory.clone() });
                let mut plans = vec![plan(VerifyMode::Authored); count];
                if case == "zero" {
                    plans[0].agent_budget = Some(Duration::ZERO);
                }
                if case.starts_with("short-") {
                    plans[0].agent_budget = Some(match case {
                        "short-500ms" => Duration::from_millis(500),
                        "short-1s" => Duration::from_secs(1),
                        "short-15s" => Duration::from_secs(15),
                        "short-before-boundary" => {
                            Duration::from_secs(16) - Duration::from_nanos(1)
                        }
                        "short-boundary" => Duration::from_secs(16),
                        "short-after-boundary" => Duration::from_secs(16) + Duration::from_nanos(1),
                        _ => panic!("unexpected test case"),
                    });
                }
                // Different actual ordinal budgets exercise repeated plan lookup.
                if count > 1 {
                    plans[1].agent_budget = Some(Duration::from_secs(73));
                    if case == "transition-policy" {
                        plans[1].networks.agent = PhaseNetwork::Public;
                    }
                }
                let events = RefCell::new(Vec::new());
                let cancellation = CancelLatch::new();
                if case == "cancel-before" {
                    cancellation.fire(CancelSource::Operator);
                }
                let mut lifecycle = OracleDiskPublication {
                    directories: &directories,
                    events: &events,
                    state: &state,
                    cancellation: matches!(
                        case,
                        "cancel-after-closure" | "cancel-final-publication"
                    )
                    .then_some(&cancellation),
                    cancel_on_agent_closed: case == "cancel-final-publication",
                };
                let run = if case == "single-ordinary" {
                    run_oracle_attempt(&task, plans[0], &svc, None, None).await
                } else {
                    let started =
                        (case == "cancel-solve").then(|| state.block_next_agent("networks"));
                    let mut freeze = DiskFreeze {
                        svc: &svc,
                        io_cancellation: &cancellation,
                        directories: &directories,
                        cancellation: (case == "cancel-frozen").then_some(&cancellation),
                    };
                    let mut publisher = DiskWitness(&directories);
                    let mut sink = DiskSink {
                        directories: &directories,
                        events: &events,
                        fail_closure: (case == "closure-error").then_some(0),
                    };
                    let execution = run_oracle_attempt(
                        &task,
                        plans[0],
                        &svc,
                        Some(&cancellation),
                        Some(OracleProgramContext {
                            plans: &plans,
                            step_directories: &directories,
                            trial: &trial,
                            plan_digest: "actual-oracle-program-fixture",
                            verifier: ArtifactDigest::from_bytes(
                                b"ordered-original-fixture-verifiers",
                            ),
                            freeze: &mut freeze,
                            publisher: &mut publisher,
                            sink: &mut sink,
                            lifecycle: &mut lifecycle,
                        }),
                    );
                    eprintln!("{case}: original Oracle entrance future bytes {}", std::mem::size_of_val(&execution));
                    match started {
                        Some(started) => {
                            let cancel_started = async {
                                // The receipt follows actual protected Started and
                                // stdin completion; the same helper requires real Stop.
                                started.await.unwrap();
                                cancellation.fire(CancelSource::Operator);
                            };
                            let (run, ()) = tokio::join!(execution, cancel_started);
                            run
                        }
                        None => execution.await,
                    }
                };
                if matches!(case, "single" | "single-ordinary") {
                    assert_eq!(
                        state.log().iter().filter(|entry| {
                            entry.as_str() == "step-health:networks:/work/setup-one.txt"
                        }).count(),
                        1,
                        "setup must satisfy the first health probe without a timed retry",
                    );
                }
                if case == "single-ordinary" {
                    let OracleRun::Ran { record, solve } = run else {
                        panic!("one-step singleton was lost")
                    };
                    assert_eq!(solve, Some(ToolTermination::Exited { code: 0 }));
                    assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                    assert!(record.agent.is_none());
                    assert!(record.reference_solution.is_none());
                    assert!(
                        state
                            .log()
                            .iter()
                            .any(|entry| entry == "step-setup:networks")
                    );
                    assert_eq!(state.live_containers(), 0);
                    worker.close().await;
                    continue;
                }
                let OracleRun::Program {
                    result,
                    completed_prefix,
                } = run
                else {
                    panic!("{case}: singleton fallback")
                };
                assert_eq!(state.live_containers(), 0, "{case}");
                assert!(
                    state
                        .execution_identities()
                        .iter()
                        .all(|(observed, _)| observed == &execution)
                );
                if matches!(
                    case,
                    "missing"
                        | "not-directory"
                        | "provision"
                        | "solve-error"
                        | "cancel-after-closure"
                        | "transition-policy"
                ) {
                    let Err(StepProgramError::Step { step, record, .. }) = result else {
                        panic!("{case}: missing original hard failure")
                    };
                    assert!(record.agent.is_none());
                    assert!(record.agent_failure.is_none());
                    let failed_first = matches!(case, "provision" | "solve-error");
                    assert_eq!(completed_prefix.len(), usize::from(!failed_first));
                    assert_eq!(step.ordinal, u32::from(!failed_first));
                    if matches!(case, "missing" | "not-directory") {
                        assert_eq!(
                            record.reference_solution,
                            Some(ReferenceSolutionRecord::MissingSolution {})
                        );
                    }
                    if let Some(first) = completed_prefix.first() {
                        assert_eq!(first.reward(), Some(1.0));
                    }
                } else if case == "closure-error" {
                    let Err(StepProgramError::Publication { step, record, .. }) = result else {
                        panic!("closure fault did not retain original publication failure")
                    };
                    assert_eq!(step.ordinal, 0);
                    assert_eq!(record.reward(), Some(1.0));
                    assert!(record.agent.is_none());
                    assert!(completed_prefix.is_empty());
                    assert!(!directory.join("step-0/closure.json").exists());
                    assert!(!directory.join("step-1/seal.json").exists());
                    assert!(
                        !events
                            .borrow()
                            .iter()
                            .any(|event| event.starts_with("closed:"))
                    );
                } else if case == "initial-held-replaced" {
                    let outcome = result.unwrap_or_else(|error| panic!("{case}: {error:?}"));
                    assert!(completed_prefix.is_empty());
                    assert_eq!(outcome.steps.len(), 2);
                    for (ordinal, record) in outcome.steps.iter().enumerate() {
                        assert_eq!(record.reward(), Some(1.0));
                        assert!(record.agent.is_none());
                        assert!(record.teardown_errors.is_empty());
                        assert_eq!(record.reference_solution, Some(ReferenceSolutionRecord::Terminated { termination: ToolTermination::Exited { code: 0 } }));
                        let original = if ordinal == 0 { directory.join("held-original-step-0") } else { directory.join("step-1") };
                        assert!(original.join("closure.json").is_file());
                        let witness: serde_json::Value = serde_json::from_slice(&std::fs::read(original.join("witness.json")).unwrap()).unwrap();
                        assert_eq!(serde_json::from_value::<ReferenceSolutionRecord>(witness["reference_solution"].clone()).unwrap(), record.reference_solution.unwrap());
                    }
                    assert!(directory.join("held-original-step-0/custody/gen-0/agent/task-custody.jsonl").is_file());
                    assert!(!directory.join("step-0/custody").exists());
                    assert!(!directory.join("custody").exists());
                    assert_eq!(std::fs::read(directory.join("step-0/foreign")).unwrap(), b"untouched");
                    assert_eq!(state.log().iter().filter(|entry| entry.starts_with("create:")).count(), 1);
                    assert_eq!(state.log().iter().filter(|entry| entry.starts_with("verify:")).count(), 2);
                } else if case == "cancel-final-publication" {
                    let outcome = result.unwrap_or_else(|error| panic!("{case}: {error:?}"));
                    assert!(completed_prefix.is_empty());
                    assert_eq!(outcome.steps.len(), 2);
                    assert_eq!(outcome.steps[0].reward(), Some(1.0));
                    let final_record = &outcome.steps[1];
                    assert!(matches!(final_record.verification, VerifyRecord::NotRun {}));
                    assert!(final_record.reward().is_none());
                    assert!(final_record.agent.is_none());
                    assert!(final_record.agent_failure.is_none());
                    assert!(final_record.teardown_errors.is_empty());
                    assert_eq!(
                        final_record.reference_solution,
                        Some(ReferenceSolutionRecord::Terminated {
                            termination: ToolTermination::Exited { code: 0 }
                        })
                    );
                    assert!(directory.join("step-1/oracle-agent-closed.json").is_file());
                    assert!(directory.join("step-1/closure.json").is_file());
                    assert_eq!(state.live_containers(), 0);
                    assert_eq!(
                        state
                            .log()
                            .iter()
                            .filter(|entry| entry.starts_with("verify:"))
                            .count(),
                        1
                    );
                    assert_eq!(
                        state
                            .log()
                            .iter()
                            .filter(|entry| entry.starts_with("create:"))
                            .count(),
                        2,
                        "fresh verifier ran after successful cancelled publication"
                    );
                    assert!(!directory.join("step-1/custody/gen-0/verifier").exists());
                } else if matches!(case, "cancel-before" | "cancel-solve" | "cancel-frozen") {
                    let records = match result {
                        Ok(outcome) => outcome.steps,
                        Err(StepProgramError::Step { record, .. }) => vec![*record],
                        other => panic!("unexpected cancellation result {other:?}"),
                    };
                    assert_eq!(records.len(), 1);
                    assert!(records[0].agent.is_none());
                    assert!(records[0].agent_failure.is_none());
                    assert!(records[0].reward().is_none());
                    assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                    assert!(!directory.join("step-1/seal.json").exists());
                    if case == "cancel-before" {
                        assert!(records[0].reference_solution.is_none());
                        assert!(!state.log().iter().any(|entry| entry.starts_with("agent:")));
                    } else {
                        assert!(matches!(
                            records[0].reference_solution,
                            Some(ReferenceSolutionRecord::Terminated { .. })
                        ));
                        if case == "cancel-frozen" {
                            assert_eq!(
                                records[0].reference_solution,
                                Some(ReferenceSolutionRecord::Terminated {
                                    termination: ToolTermination::Exited { code: 0 },
                                })
                            );
                        }
                    }
                } else {
                    let outcome = result.unwrap_or_else(|error| panic!("{case}: {error:?}"));
                    assert!(completed_prefix.is_empty());
                    let expected = if matches!(case, "single" | "gate") {
                        1
                    } else {
                        count
                    };
                    assert_eq!(outcome.steps.len(), expected, "{case}");
                    let reward = match case {
                        "mean" => 0.5,
                        "final" | "zero" => 0.0,
                        _ => 1.0,
                    };
                    assert_eq!(
                        outcome
                            .reward
                            .as_ref()
                            .and_then(|reward| reward.metrics.get("reward").copied()),
                        Some(reward),
                        "{case}"
                    );
                    for (ordinal, record) in outcome.steps.iter().enumerate() {
                        assert!(record.agent.is_none());
                        assert!(record.agent_failure.is_none());
                        assert!(
                            record.secondary_stage_failures.is_empty(),
                            "{case}: {record:?}"
                        );
                        assert!(record.teardown_errors.is_empty());
                        let reference = if case == "zero" && ordinal == 0 {
                            ReferenceSolutionRecord::AllowanceExpired {}
                        } else {
                            ReferenceSolutionRecord::Terminated {
                                termination: ToolTermination::Exited {
                                    code: if case == "nonzero" && ordinal == 1 {
                                        17
                                    } else {
                                        0
                                    },
                                },
                            }
                        };
                        assert_eq!(record.reference_solution, Some(reference));
                        assert!(
                            directory
                                .join(format!("step-{ordinal}/closure.json"))
                                .is_file()
                        );
                        let witness = std::fs::read_to_string(
                            directory.join(format!("step-{ordinal}/witness.json")),
                        )
                        .unwrap();
                        assert!(!witness.contains("private-lower-reference-source"));
                        let witness: serde_json::Value = serde_json::from_str(&witness).unwrap();
                        let retained: ReferenceSolutionRecord =
                            serde_json::from_value(witness["reference_solution"].clone()).unwrap();
                        assert_eq!(Some(retained), record.reference_solution);
                        let mut invalid = serde_json::to_value(retained).unwrap();
                        invalid["unexpected"] = serde_json::json!(true);
                        assert!(
                            serde_json::from_value::<ReferenceSolutionRecord>(invalid).is_err()
                        );
                    }
                    if case == "mean" {
                        assert_eq!(outcome.steps.last().unwrap().reward(), Some(0.0));
                    }
                    if case.starts_with("short-") {
                        let log = state.log();
                        assert_eq!(
                            log.iter()
                                .filter(|entry| entry.starts_with("agent:"))
                                .count(),
                            2,
                            "{case}"
                        );
                        assert_eq!(
                            log.iter()
                                .filter(|entry| entry.starts_with("verify:"))
                                .count(),
                            2,
                            "{case}"
                        );
                        assert_eq!(
                            outcome.steps[0].reward(),
                            Some(1.0),
                            "{case}: selected solution mutation is missing"
                        );
                        assert_eq!(
                            outcome.steps[1].reward(),
                            Some(1.0),
                            "{case}: original mutation did not survive"
                        );
                    }
                    if case == "zero" {
                        // The first window expired before dispatch; only the second
                        // solution ran, while both actual states were verified.
                        let log = state.log();
                        assert_eq!(
                            log.iter()
                                .filter(|entry| entry.starts_with("agent:"))
                                .count(),
                            1
                        );
                        assert_eq!(
                            log.iter()
                                .filter(|entry| entry.starts_with("verify:"))
                                .count(),
                            2
                        );
                        assert_eq!(outcome.steps[0].reward(), Some(0.0));
                    }
                    assert_eq!(
                        state
                            .log()
                            .iter()
                            .filter(|entry| entry.starts_with("create:"))
                            .count(),
                        if matches!(case, "separate" | "cancel-final-publication") {
                            3
                        } else {
                            1
                        },
                        "{case}: original environment was reprovisioned"
                    );
                    if matches!(case, "separate" | "cancel-final-publication") {
                        assert!(directory.join("step-1/oracle-agent-closed.json").is_file());
                        for ordinal in 0..2 {
                            assert!(
                                directory
                                    .join(format!(
                                        "step-{ordinal}/custody/gen-0/verifier/task-custody.jsonl"
                                    ))
                                    .is_file()
                            );
                        }
                    }
                }
                worker.close().await;
                if case == "initial-held-replaced" {
                    use aiperf_core::fsio::artifact_file::open_directory_at;
                    let custody = open_directory_at(&directories[0], "custody").unwrap();
                    let generation = open_directory_at(&custody, "gen-0").unwrap();
                    let agent = open_directory_at(&generation, "agent").unwrap();
                    let observed = crate::execution::task_custody::recording::TaskResourceCustodyRecorder::read_existing(
                        &agent, &execution, crate::model::wire::task::runtime::TaskRole::Agent,
                    ).unwrap();
                    assert_eq!(observed.history.execution(), &execution);
                    assert_eq!(observed.history.role(), crate::model::wire::task::runtime::TaskRole::Agent);
                    assert!(observed.history.unresolved_resources().next().is_none());
                }
            }
        }))
        .await;
                });
        })
        .unwrap()
        .join()
        .unwrap();
}
