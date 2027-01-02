// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral execution sequencing for explicit benchmark steps.

use crate::execution::ArtifactDigest;
use crate::model::wire::verifier::RewardDocument;

use super::EvalExecutionError;
use crate::model::wire::plan::{
    BenchmarkExecutionPlan, BenchmarkStepPlan, MultiStepRewardStrategy,
};

/// Immutable output from one successfully verified benchmark step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepExecutionResult {
    /// Authored name of the completed step.
    pub name: String,
    /// Immutable artifacts captured after the step agent completed.
    pub artifacts: Vec<(String, ArtifactDigest)>,
    /// Finite reward metrics emitted by the step verifier.
    pub reward: RewardDocument,
}

/// Immutable output from a successfully completed multi-step benchmark.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiStepExecutionResult {
    /// Verified step outputs in authored order.
    pub steps: Vec<StepExecutionResult>,
    /// Selected program reward; an empty Mean key union remains absent.
    pub reward: Option<RewardDocument>,
    /// Immutable identity of the verifier selected for the benchmark.
    pub verifier: ArtifactDigest,
    /// Local Docker image facts, absent for local and unadmitted image sources.
    pub image_binding: Option<super::DockerUnverifiedNativeBinding>,
}

/// Backend operations needed to execute one resolved benchmark step.
pub trait BenchmarkStepSession {
    /// Prepares the step's environment before its agent phase: uploads the
    /// authored `steps/<name>/workdir/` overlay into the environment workdir,
    /// runs its `setup.sh` when present, then the step's readiness healthcheck
    /// (pinned Harbor `_prepare_step` order). A failure
    /// aborts the sequence before the step's agent runs.
    fn prepare_step(&mut self, step: &BenchmarkStepPlan) -> Result<(), EvalExecutionError>;

    /// Runs the externally supplied agent command for one step.
    fn run_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        command: &[String],
    ) -> Result<(), EvalExecutionError>;

    /// Captures the step's effective artifact declarations.
    fn collect_artifacts(
        &mut self,
        step: &BenchmarkStepPlan,
    ) -> Result<Vec<(String, ArtifactDigest)>, EvalExecutionError>;

    /// Runs the step verifier against its captured artifacts.
    fn run_verifier(
        &mut self,
        step: &BenchmarkStepPlan,
        artifacts: &[(String, ArtifactDigest)],
    ) -> Result<RewardDocument, EvalExecutionError>;
}

/// Executes every resolved benchmark step and aggregates their verified rewards.
pub fn execute_benchmark_steps(
    plan: &BenchmarkExecutionPlan,
    command: &[String],
    verifier: ArtifactDigest,
    session: &mut dyn BenchmarkStepSession,
) -> Result<MultiStepExecutionResult, EvalExecutionError> {
    let mut steps = Vec::with_capacity(plan.steps().len());
    for step in plan.steps() {
        session.prepare_step(step)?;
        session.run_agent(step, command)?;
        let artifacts = session.collect_artifacts(step)?;
        let reward = session.run_verifier(step, &artifacts)?;
        // Pinned Harbor `_should_stop_after_step`: an unmet `min_reward` gate
        // skips the remaining steps without failing the trial; a legitimate
        // finite reward below the threshold is not an infrastructure error.
        let gated = step
            .min_reward()
            .and_then(|gate| gate.failure(Some(&reward.metrics)));
        steps.push(StepExecutionResult {
            name: step.name().to_owned(),
            artifacts,
            reward,
        });
        if gated.is_some() {
            break;
        }
    }

    let reward = aggregate_rewards(
        plan.multi_step_reward_strategy()
            .ok_or(EvalExecutionError::InvalidRecipe(
                "multi-step reward strategy",
            ))?,
        &steps,
    )?;
    Ok(MultiStepExecutionResult {
        steps,
        reward,
        verifier,
        image_binding: None,
    })
}

fn aggregate_rewards(
    strategy: MultiStepRewardStrategy,
    steps: &[StepExecutionResult],
) -> Result<Option<RewardDocument>, EvalExecutionError> {
    let rewards = steps
        .iter()
        .map(|step| Some(&step.reward))
        .collect::<Vec<_>>();
    strategy.select(&rewards)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, VecDeque};

    use crate::execution::ArtifactDigest;
    use crate::model::wire::plan::NetworkPolicy;
    use crate::model::wire::plan::{
        EnvBinding, EnvironmentPlan, ImageSource, PhasePlan, StepMinReward, VerifierPlan,
    };
    use crate::model::wire::verifier::VerifierMode;

    use super::*;

    #[test]
    fn runs_each_step_in_order_with_its_instruction() {
        let agent_command = vec!["agent".to_owned(), "--safe".to_owned()];
        let mut session = RecordingStepSession::with_rewards([
            reward([("score", 1.0)]),
            reward([("score", 3.0)]),
        ]);

        let result = execute_benchmark_steps(
            &plan(MultiStepRewardStrategy::Mean),
            &agent_command,
            ArtifactDigest::from_bytes(b"verifier"),
            &mut session,
        )
        .unwrap();

        assert_eq!(
            session.events,
            vec![
                "prepare(one)",
                "agent(one):First instruction.:agent --safe",
                "collect(one)",
                "verify(one)",
                "prepare(two)",
                "agent(two):Second instruction.:agent --safe",
                "collect(two)",
                "verify(two)",
            ]
        );
        assert_eq!(
            result
                .steps
                .iter()
                .map(|step| step.name.as_str())
                .collect::<Vec<_>>(),
            vec!["one", "two"]
        );
        assert_eq!(result.reward, Some(reward([("score", 2.0)])));
    }

    #[test]
    fn means_the_union_of_reward_metrics() {
        let mut session = RecordingStepSession::with_rewards([
            reward([("accuracy", 1.0), ("cost", 2.0)]),
            reward([("accuracy", 0.5), ("latency", 4.0)]),
        ]);

        let result = execute_benchmark_steps(
            &plan(MultiStepRewardStrategy::Mean),
            &["agent".to_owned()],
            ArtifactDigest::from_bytes(b"verifier"),
            &mut session,
        )
        .unwrap();

        assert_eq!(
            result.reward,
            Some(reward([
                ("accuracy", 0.75),
                ("cost", 1.0),
                ("latency", 2.0)
            ]))
        );
    }

    #[test]
    fn means_extreme_finite_reward_metrics_without_overflow() {
        let mut session = RecordingStepSession::with_rewards([
            reward([("score", f64::MAX)]),
            reward([("score", f64::MAX)]),
        ]);

        let result = execute_benchmark_steps(
            &plan(MultiStepRewardStrategy::Mean),
            &["agent".to_owned()],
            ArtifactDigest::from_bytes(b"verifier"),
            &mut session,
        );

        assert_eq!(result.unwrap().reward, Some(reward([("score", f64::MAX)])));
    }

    #[test]
    fn preserves_three_equal_extreme_reward_metrics_exactly() {
        let mut session = RecordingStepSession::with_rewards([
            reward([("score", f64::MAX)]),
            reward([("score", f64::MAX)]),
            reward([("score", f64::MAX)]),
        ]);

        let result = execute_benchmark_steps(
            &plan_with_step_count(MultiStepRewardStrategy::Mean, 3),
            &["agent".to_owned()],
            ArtifactDigest::from_bytes(b"verifier"),
            &mut session,
        );

        assert_eq!(result.unwrap().reward, Some(reward([("score", f64::MAX)])));
    }

    #[test]
    fn uses_the_last_reward_for_final_strategy() {
        let mut session = RecordingStepSession::with_rewards([
            reward([("accuracy", 1.0), ("cost", 2.0)]),
            reward([("latency", 4.0)]),
        ]);

        let result = execute_benchmark_steps(
            &plan(MultiStepRewardStrategy::Final),
            &["agent".to_owned()],
            ArtifactDigest::from_bytes(b"verifier"),
            &mut session,
        )
        .unwrap();

        assert_eq!(result.reward, Some(reward([("latency", 4.0)])));
    }

    #[test]
    fn stops_after_the_first_phase_error() {
        for (phase, expected_events, error) in [
            (
                StepFailure::Prepare,
                vec!["prepare(one)"],
                EvalExecutionError::ProcessFailure("setup failed".to_owned()),
            ),
            (
                StepFailure::Agent,
                vec!["prepare(one)", "agent(one):First instruction.:agent"],
                EvalExecutionError::ProcessFailure("agent failed".to_owned()),
            ),
            (
                StepFailure::Collection,
                vec![
                    "prepare(one)",
                    "agent(one):First instruction.:agent",
                    "collect(one)",
                ],
                EvalExecutionError::ArtifactCollection("collect failed".to_owned()),
            ),
            (
                StepFailure::Verifier,
                vec![
                    "prepare(one)",
                    "agent(one):First instruction.:agent",
                    "collect(one)",
                    "verify(one)",
                ],
                EvalExecutionError::ProcessFailure("verify failed".to_owned()),
            ),
        ] {
            let mut session = RecordingStepSession::failing(phase);

            assert_eq!(
                execute_benchmark_steps(
                    &plan(MultiStepRewardStrategy::Mean),
                    &["agent".to_owned()],
                    ArtifactDigest::from_bytes(b"verifier"),
                    &mut session,
                ),
                Err(error)
            );
            assert_eq!(session.events, expected_events);
        }
    }

    #[test]
    fn min_reward_stop_skips_remaining_steps_without_failing() {
        let mut gated = plan(MultiStepRewardStrategy::Mean);
        let mut one = gated.steps[0].clone();
        one = one.with_step_inputs(Some(StepMinReward::reward(2.0).unwrap()), None, false);
        gated.steps[0] = one;
        let mut session = RecordingStepSession::with_rewards([
            reward([("reward", 1.0)]),
            reward([("reward", 3.0)]),
        ]);

        let result = execute_benchmark_steps(
            &gated,
            &["agent".to_owned()],
            ArtifactDigest::from_bytes(b"verifier"),
            &mut session,
        )
        .unwrap();

        assert_eq!(
            session.events,
            vec![
                "prepare(one)",
                "agent(one):First instruction.:agent",
                "collect(one)",
                "verify(one)",
            ]
        );
        assert_eq!(result.steps.len(), 1);
        assert_eq!(result.reward, Some(reward([("reward", 1.0)])));
    }

    #[test]
    fn min_reward_met_continues_to_the_next_step() {
        let mut gated = plan(MultiStepRewardStrategy::Final);
        let mut one = gated.steps[0].clone();
        one = one.with_step_inputs(
            Some(
                StepMinReward::metrics(BTreeMap::from([
                    ("reward".to_owned(), 1.0),
                    ("cost".to_owned(), 2.0),
                ]))
                .unwrap(),
            ),
            None,
            false,
        );
        gated.steps[0] = one;
        let mut session = RecordingStepSession::with_rewards([
            reward([("reward", 1.0), ("cost", 2.0)]),
            reward([("reward", 0.5)]),
        ]);

        let result = execute_benchmark_steps(
            &gated,
            &["agent".to_owned()],
            ArtifactDigest::from_bytes(b"verifier"),
            &mut session,
        )
        .unwrap();

        assert_eq!(result.steps.len(), 2);
        assert_eq!(result.reward, Some(reward([("reward", 0.5)])));
    }

    #[test]
    fn min_reward_missing_key_reads_as_negative_infinity() {
        let gate = StepMinReward::reward(0.5).unwrap();
        assert!(gate.failure(None).is_some());
        assert!(gate.failure(Some(&BTreeMap::new())).is_some());
        assert!(
            gate.failure(Some(&BTreeMap::from([("reward".to_owned(), 0.5)])))
                .is_none()
        );
    }

    #[test]
    fn empty_verified_mean_is_absent_without_rejecting_the_program() {
        let mut session = RecordingStepSession::with_rewards([reward([]), reward([])]);
        let result = execute_benchmark_steps(
            &plan(MultiStepRewardStrategy::Mean),
            &["agent".to_owned()],
            ArtifactDigest::from_bytes(b"verifier"),
            &mut session,
        )
        .unwrap();
        assert_eq!(result.steps.len(), 2);
        assert!(
            result
                .steps
                .iter()
                .all(|step| step.reward.metrics.is_empty())
        );
        assert_eq!(result.reward, None);
        assert_eq!(session.events.last().unwrap(), "verify(two)");
    }

    #[test]
    fn empty_verified_step_still_counts_in_program_mean() {
        let mut session =
            RecordingStepSession::with_rewards([reward([]), reward([("reward", 1.0)])]);
        let result = execute_benchmark_steps(
            &plan(MultiStepRewardStrategy::Mean),
            &["agent".to_owned()],
            ArtifactDigest::from_bytes(b"verifier"),
            &mut session,
        )
        .unwrap();
        assert_eq!(result.steps.len(), 2);
        assert_eq!(result.reward, Some(reward([("reward", 0.5)])));
    }

    #[test]
    fn empty_final_verified_document_remains_present() {
        let mut session =
            RecordingStepSession::with_rewards([reward([("reward", 1.0)]), reward([])]);
        let result = execute_benchmark_steps(
            &plan(MultiStepRewardStrategy::Final),
            &["agent".to_owned()],
            ArtifactDigest::from_bytes(b"verifier"),
            &mut session,
        )
        .unwrap();
        assert_eq!(result.steps.len(), 2);
        assert_eq!(result.reward, Some(reward([])));
    }

    #[derive(Clone, Copy)]
    enum StepFailure {
        Prepare,
        Agent,
        Collection,
        Verifier,
    }

    struct RecordingStepSession {
        events: Vec<String>,
        rewards: VecDeque<RewardDocument>,
        failure: Option<StepFailure>,
    }

    impl RecordingStepSession {
        fn with_rewards(rewards: impl IntoIterator<Item = RewardDocument>) -> Self {
            Self {
                events: Vec::new(),
                rewards: rewards.into_iter().collect(),
                failure: None,
            }
        }

        fn failing(failure: StepFailure) -> Self {
            Self {
                events: Vec::new(),
                rewards: VecDeque::new(),
                failure: Some(failure),
            }
        }
    }

    impl BenchmarkStepSession for RecordingStepSession {
        fn prepare_step(&mut self, step: &BenchmarkStepPlan) -> Result<(), EvalExecutionError> {
            self.events.push(format!("prepare({})", step.name()));
            if matches!(self.failure, Some(StepFailure::Prepare)) {
                return Err(EvalExecutionError::ProcessFailure(
                    "setup failed".to_owned(),
                ));
            }
            Ok(())
        }

        fn run_agent(
            &mut self,
            step: &BenchmarkStepPlan,
            command: &[String],
        ) -> Result<(), EvalExecutionError> {
            self.events.push(format!(
                "agent({}):{}:{}",
                step.name(),
                step.instruction().trim(),
                command.join(" ")
            ));
            if matches!(self.failure, Some(StepFailure::Agent)) {
                return Err(EvalExecutionError::ProcessFailure(
                    "agent failed".to_owned(),
                ));
            }
            Ok(())
        }

        fn collect_artifacts(
            &mut self,
            step: &BenchmarkStepPlan,
        ) -> Result<Vec<(String, ArtifactDigest)>, EvalExecutionError> {
            self.events.push(format!("collect({})", step.name()));
            if matches!(self.failure, Some(StepFailure::Collection)) {
                return Err(EvalExecutionError::ArtifactCollection(
                    "collect failed".to_owned(),
                ));
            }
            Ok(vec![(
                format!("{}.txt", step.name()),
                ArtifactDigest::from_bytes(step.name().as_bytes()),
            )])
        }

        fn run_verifier(
            &mut self,
            step: &BenchmarkStepPlan,
            _: &[(String, ArtifactDigest)],
        ) -> Result<RewardDocument, EvalExecutionError> {
            self.events.push(format!("verify({})", step.name()));
            if matches!(self.failure, Some(StepFailure::Verifier)) {
                return Err(EvalExecutionError::ProcessFailure(
                    "verify failed".to_owned(),
                ));
            }
            self.rewards
                .pop_front()
                .ok_or_else(|| EvalExecutionError::ProcessFailure("missing reward".to_owned()))
        }
    }

    fn plan(strategy: MultiStepRewardStrategy) -> BenchmarkExecutionPlan {
        plan_with_step_count(strategy, 2)
    }

    fn plan_with_step_count(
        strategy: MultiStepRewardStrategy,
        step_count: usize,
    ) -> BenchmarkExecutionPlan {
        let environment = environment();
        let agent = phase();
        let verifier = verifier(&environment);
        BenchmarkExecutionPlan {
            environment,
            agent: agent.clone(),
            verifier: verifier.clone(),
            artifacts: Vec::new(),
            compose: None,
            steps: [
                ("one", "First instruction."),
                ("two", "Second instruction."),
                ("three", "Third instruction."),
            ]
            .into_iter()
            .take(step_count)
            .map(|(name, instruction)| {
                BenchmarkStepPlan::new(
                    name.to_owned(),
                    instruction.to_owned(),
                    "tests".to_owned(),
                    agent.clone(),
                    verifier.clone(),
                    Vec::new(),
                )
            })
            .collect(),
            has_explicit_steps: true,
            multi_step_reward_strategy: Some(strategy),
        }
    }

    fn environment() -> EnvironmentPlan {
        EnvironmentPlan {
            accelerators: Default::default(),
            image_source: ImageSource::task_dockerfile(ArtifactDigest::from_bytes(b"Dockerfile")),
            resources: None,
            mcp_servers: Vec::new(),
            skills_dir: None,
            workdir: None,
            user: None,
            env: BTreeMap::<String, EnvBinding>::new(),
            network: NetworkPolicy::public(),
            healthcheck: None,
        }
    }

    fn phase() -> PhasePlan {
        PhasePlan {
            user: None,
            env: BTreeMap::new(),
            network: NetworkPolicy::public(),
            timeout: None,
        }
    }

    fn verifier(environment: &EnvironmentPlan) -> VerifierPlan {
        VerifierPlan {
            phase: phase(),
            mode: VerifierMode::Shared,
            environment: environment.clone(),
            storage_mb: None,
            definition: None,
        }
    }

    fn reward(entries: impl IntoIterator<Item = (&'static str, f64)>) -> RewardDocument {
        RewardDocument::new(
            entries
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value))
                .collect(),
        )
        .unwrap()
    }
}
