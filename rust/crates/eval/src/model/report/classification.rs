// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trial classification: the outcome vocabulary for the native eval suite.
//!
//! [`classify_trial`]'s verification inputs ([`VerificationOutcome`],
//! [`VerifierFailure`], [`NotRunReason`]) live here, below run-composition
//! consumers. Their fields stay inside the owner crates:
//! [`FiniteScore`] and [`Authority`] are this crate's, and [`BlobRef`],
//! [`AgentOutcome`], [`AgentStopReason`], [`HarnessFaultCode`] and
//! [`InfrastructureCause`] are `aiperf-agent-model`'s. This crate never names a
//! run-composition crate's type.

use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ChildFault;
use aiperf_core::model::agent::stop::HarnessFaultCode;
use aiperf_core::model::agent::stop::InfrastructureCause;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::BlobRef;
use serde::{Deserialize, Serialize};

use crate::model::report::vocabulary::{Authority, FiniteScore};

/// Proven-clean task admission failures, distinct from execution infrastructure
/// loss. Only exact cleanup (or proof of no create) permits this public cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionFailure {
    /// The bounded placement wait ended without admission.
    Exhausted,
    /// A definite permanent admission refusal prevented task creation.
    Refused,
}

crate::model::report::serde_util::strict_unit_enum!(
    AdmissionFailure,
    "admission failure",
    "exhausted" => AdmissionFailure::Exhausted,
    "refused" => AdmissionFailure::Refused,
);

impl From<AdmissionFailure> for NotRunReason {
    fn from(cause: AdmissionFailure) -> Self {
        match cause {
            AdmissionFailure::Exhausted => Self::AdmissionExhausted,
            AdmissionFailure::Refused => Self::AdmissionRefused,
        }
    }
}

/// Why a trial's verification produced no reward.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NotRunReason {
    /// The trial's environment never opened, so no agent ran and there is
    /// nothing to verify. Classified [`TrialClassification::InfrastructureFailed`]
    /// when no agent outcome exists (the transient factory failure the suite
    /// retries); an agent outcome contradicts it and fails closed to
    /// [`ExclusionReason::InvalidEnvironment`].
    EnvironmentOpen,
    /// Placement wait exhausted and exact pending-task cleanup is established.
    AdmissionExhausted,
    /// Permanent admission refusal of a task that was never created, so no
    /// custody of that task is owed. At `provision` that is the whole trial;
    /// at `verify` it is the verifier task only — the trial's agent task is
    /// still retained and the caller closes it.
    AdmissionRefused,
    /// Post-terminal evidence showed the environment cannot support model
    /// attribution. Never retried: the trial executed and its evidence is
    /// invalid.
    InvalidEnvironment,
    /// A valid environment and a finished agent produced no
    /// model-attributable verifier input (a sealed submission-only truncation
    /// with nothing to freeze).
    NoVerifierInput,
    /// The task declares no verification (a diagnostic or non-accuracy
    /// trial). Counted separately from [`TrialClassification::Excluded`].
    VerifierNotApplicable,
}

crate::model::report::serde_util::strict_unit_enum!(
    NotRunReason,
    "not-run reason",
    "environment_open" => NotRunReason::EnvironmentOpen,
    "admission_exhausted" => NotRunReason::AdmissionExhausted,
    "admission_refused" => NotRunReason::AdmissionRefused,
    "invalid_environment" => NotRunReason::InvalidEnvironment,
    "no_verifier_input" => NotRunReason::NoVerifierInput,
    "verifier_not_applicable" => NotRunReason::VerifierNotApplicable,
);

/// Why the verifier did not produce a trustworthy reward.
///
/// Every variant is an infrastructure fault: the verify stage's environment,
/// container, or evidence storage failed. Except where the variant says
/// otherwise, the suite reruns verification only, on the frozen patch; a
/// verifier failure is never a model outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifierFailure {
    /// The verify environment could not be opened.
    EnvironmentOpen,
    /// The frozen workspace or the verifier container was lost
    /// mid-verification.
    ContainerLost,
    /// The verifier's reward or report evidence could not be persisted.
    EvidenceStorage,
    /// The freeze stage failed before completing its evidence capture (the
    /// patch capture itself, the agent command quiescence preceding it, or a
    /// later stage step such as diagnostic-provenance capture or fresh-verify
    /// publication); exact task custody is unproven, but no container loss is
    /// claimed. A frozen patch may still have been retained by an earlier
    /// step in the stage; the scheduler selects the rerun scope from the
    /// retained input's recorded trust, never from this cause.
    FreezeFailed,
}

crate::model::report::serde_util::strict_unit_enum!(
    VerifierFailure,
    "verifier failure",
    "environment_open" => VerifierFailure::EnvironmentOpen,
    "container_lost" => VerifierFailure::ContainerLost,
    "evidence_storage" => VerifierFailure::EvidenceStorage,
    "freeze_failed" => VerifierFailure::FreezeFailed,
);

impl VerifierFailure {
    /// The shared infrastructure cause this failure classifies as.
    pub const fn cause(self) -> InfrastructureCause {
        match self {
            Self::EnvironmentOpen => InfrastructureCause::EnvironmentOpen,
            Self::ContainerLost => InfrastructureCause::ContainerLost,
            Self::EvidenceStorage => InfrastructureCause::TrajectoryStorage,
            Self::FreezeFailed => InfrastructureCause::FreezeFailed,
        }
    }
}

/// The outcome of a trial's verification stage.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VerificationOutcome {
    /// Verification produced a trustworthy reward with sealed provenance.
    Verified {
        /// The selected finite reward.
        reward: FiniteScore,
        /// The segregated score authority; different authorities never pool.
        authority: Authority,
        /// The sealed verifier report payload, when the execution path
        /// sealed one (a seed trial record carries no sealed blob to reference, so
        /// the report/compare derive path carries `None`).
        report: Option<BlobRef>,
    },
    /// The verifier failed on infrastructure grounds.
    VerifierFailed {
        /// Which verifier infrastructure fault occurred.
        failure: VerifierFailure,
    },
    /// Authored verification settled without a usable reward; terminal, not infrastructure.
    NoReward,
    /// Verification did not run.
    NotRun {
        /// Why verification did not run.
        reason: NotRunReason,
    },
}

/// Why an intended trial is excluded from native scored denominators.
/// Authored dataset metrics still count terminal null rewards as zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionReason {
    /// Source or resolved-plan identity is invalid. Produced at plan or suite
    /// level; a source-invalid task admits no trial, so
    /// [`classify_trial`] never emits this variant.
    InvalidSource,
    /// The bounded placement wait ended, with exact task cleanup established.
    AdmissionExhausted,
    /// Permanent admission refusal of a task that was never created, so it
    /// holds no unresolved ownership.
    AdmissionRefused,
    /// The environment's evidence cannot support attribution.
    InvalidEnvironment,
    /// Model or provider measurement is invalid: the provider failed before a
    /// model-attributable terminal.
    InvalidMeasurement,
    /// Action or adapter protocol evidence is invalid. Produced at plan or
    /// suite level, like [`ExclusionReason::InvalidSource`].
    InvalidProtocol,
    /// Verifier evidence establishes no usable scalar score or score authority.
    InvalidVerifier,
    /// The operator or a phase boundary cancelled the trial.
    Cancelled,
}

crate::model::report::serde_util::strict_unit_enum!(
    ExclusionReason,
    "exclusion reason",
    "invalid_source" => ExclusionReason::InvalidSource,
    "admission_exhausted" => ExclusionReason::AdmissionExhausted,
    "admission_refused" => ExclusionReason::AdmissionRefused,
    "invalid_environment" => ExclusionReason::InvalidEnvironment,
    "invalid_measurement" => ExclusionReason::InvalidMeasurement,
    "invalid_protocol" => ExclusionReason::InvalidProtocol,
    "invalid_verifier" => ExclusionReason::InvalidVerifier,
    "cancelled" => ExclusionReason::Cancelled,
);

/// Why a validly executed trial carries no score.
///
/// Unscored trials are counted separately from excluded ones: the
/// environment and the agent's finish are valid, so the trial is evidence,
/// just not a score.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UnscoredReason {
    /// No model-attributable verifier input exists.
    NoVerifierInput,
    /// No verifier applies to this task.
    VerifierNotApplicable,
}

crate::model::report::serde_util::strict_unit_enum!(
    UnscoredReason,
    "unscored reason",
    "no_verifier_input" => UnscoredReason::NoVerifierInput,
    "verifier_not_applicable" => UnscoredReason::VerifierNotApplicable,
);

/// The classification of one executed trial.
///
/// This is the report- and journal-level bucket: scored trials enter the
/// pass/fail denominators, excluded trials are listed with their reason,
/// unscored trials are counted separately, infrastructure failures are
/// retryable and mark a run incomplete, and harness faults are genuine
/// invariant breaks.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TrialClassification {
    /// A verified, model-attributable score.
    Scored {
        /// Whether the trial passed under the binary Harbor reward
        /// convention (`reward == 1.0`; the predicate
        /// [`crate::model::report::vocabulary::PassPredicate::equals_one`] admits). A partial
        /// reward is a retained score, not a pass; threshold-based pass
        /// derives from the trial row's retained reward in the suite's
        /// statistics, not from this classification.
        passed: bool,
        /// The segregated score authority.
        authority: Authority,
    },
    /// Excluded from every denominator, never retried.
    Excluded {
        /// Why the trial is excluded.
        reason: ExclusionReason,
    },
    /// Valid evidence without a score; counted separately from exclusions.
    Unscored {
        /// Why the trial carries no score.
        reason: UnscoredReason,
    },
    /// An infrastructure fault consumed the trial; retryable.
    InfrastructureFailed {
        /// The shared infrastructure cause.
        cause: InfrastructureCause,
        /// Executions consumed for this classification. [`classify_trial`]
        /// classifies one execution and always emits `1`; the suite's retry
        /// path owns accumulation across retries.
        trials: u32,
    },
    /// A harness invariant broke; never reachable from a normal trial end.
    HarnessFault {
        /// Which invariant broke.
        code: HarnessFaultCode,
    },
}

/// Classifies one executed trial from its agent outcome and verification
/// outcome. Pure and exhaustive: every input combination maps to exactly one
/// classification and nothing panics.
///
/// Precedence: a non-verifiable agent stop (one for which
/// [`AgentStopReason::needs_verification`] is false) dominates the
/// verification axis — the trial's terminal evidence comes from the stop,
/// and a claimed verification cannot launder a non-attributable stop into a
/// score. A delegated subtree's infrastructure death
/// ([`AgentOutcome::child_fault`]) dominates the same axis for a
/// verifiable stop: the parent session keeps running after a child's
/// infrastructure death and can end `Submitted`, but the trial ran on
/// broken infrastructure and never scores on it — the fault classifies
/// exactly as the same stop would at the root. Verification drives the
/// classification only for fault-free verifiable stops (submission, limits,
/// context overflow, format errors, the model-attributable provider refusal)
/// and for oracle trials (`agent` is `None`), which run the task's solution
/// through the same freeze → verify path. The match is exhaustive over both
/// stop enums, so a future variant fails to compile here rather than silently
/// acquiring a classification.
#[must_use]
pub fn classify_trial(
    agent: Option<&AgentOutcome>,
    verification: &VerificationOutcome,
) -> TrialClassification {
    if let Some(outcome) = agent {
        match outcome.stop {
            // A trajectory-writer I/O error stops the session as a harness
            // fault but classifies as the storage infrastructure failure it
            // is; the disk watermark pauses admission.
            AgentStopReason::HarnessFault {
                code: HarnessFaultCode::TrajectoryWrite,
            } => {
                return TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::TrajectoryStorage,
                    trials: 1,
                };
            }
            AgentStopReason::HarnessFault { code } => {
                return TrialClassification::HarnessFault { code };
            }
            // An unproven termination removes the exact container; the
            // trial is the retryable container loss, never a score.
            AgentStopReason::SandboxLost => {
                return TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::ContainerLost,
                    trials: 1,
                };
            }
            // Deliberate cancellation is never scored and never retried.
            AgentStopReason::Cancelled { .. } => {
                return TrialClassification::Excluded {
                    reason: ExclusionReason::Cancelled,
                };
            }
            // The provider axis failed before a model-attributable terminal:
            // excluded with invalid measurement evidence, never scored.
            AgentStopReason::ProviderFailed {
                class:
                    ProviderFailureClass::Unavailable
                    | ProviderFailureClass::RateLimitExhausted
                    | ProviderFailureClass::Malformed
                    | ProviderFailureClass::Auth
                    | ProviderFailureClass::ModelNotFound
                    | ProviderFailureClass::RequestRejected,
            } => {
                return TrialClassification::Excluded {
                    reason: ExclusionReason::InvalidMeasurement,
                };
            }
            // Verifiable stops: verification drives the classification below.
            AgentStopReason::Submitted
            | AgentStopReason::Limit { .. }
            | AgentStopReason::ContextOverflow
            | AgentStopReason::FormatErrors { .. }
            | AgentStopReason::ProviderFailed {
                class: ProviderFailureClass::Refused,
            } => {}
        }
        // A delegated subtree's infrastructure death dominates the
        // verification axis like the root's own non-attributable stop: the
        // trial ran on broken infrastructure, and a verified reward on it
        // is never a score.
        if let Some(fault) = outcome.child_fault {
            return match fault {
                // The same split the root's own stop gets: a trajectory-writer
                // I/O error is the storage infrastructure failure it is.
                ChildFault::HarnessFault {
                    code: HarnessFaultCode::TrajectoryWrite,
                } => TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::TrajectoryStorage,
                    trials: 1,
                },
                ChildFault::HarnessFault { code } => TrialClassification::HarnessFault { code },
                // The provider axis failed before a model-attributable
                // terminal inside the delegated subtree: excluded with
                // invalid measurement evidence, never scored.
                ChildFault::ProviderFailed { .. } => TrialClassification::Excluded {
                    reason: ExclusionReason::InvalidMeasurement,
                },
            };
        }
    }
    classify_verification(agent.is_some(), verification)
}

/// Classifies established verification without inventing a native session outcome.
/// Execution presence detects a contradictory never-opened environment; neither
/// this flag nor this projection establishes verifier or process authority.
#[must_use]
pub fn classify_verification(
    has_agent_execution: bool,
    verification: &VerificationOutcome,
) -> TrialClassification {
    match verification {
        VerificationOutcome::Verified {
            reward, authority, ..
        } => {
            if *authority == Authority::Unverified {
                // A claimed verification without an established score
                // authority is untrustworthy verifier evidence, not a score.
                TrialClassification::Excluded {
                    reason: ExclusionReason::InvalidVerifier,
                }
            } else {
                TrialClassification::Scored {
                    passed: reward.get() == 1.0,
                    authority: *authority,
                }
            }
        }
        VerificationOutcome::NoReward => TrialClassification::Excluded {
            reason: ExclusionReason::InvalidVerifier,
        },
        // A verifier failure is an infrastructure failure, never scored.
        VerificationOutcome::VerifierFailed { failure } => {
            TrialClassification::InfrastructureFailed {
                cause: failure.cause(),
                trials: 1,
            }
        }
        VerificationOutcome::NotRun { reason } => match reason {
            NotRunReason::EnvironmentOpen => {
                if has_agent_execution {
                    // An agent outcome contradicts "the environment never
                    // opened"; fail closed without scoring or retrying.
                    TrialClassification::Excluded {
                        reason: ExclusionReason::InvalidEnvironment,
                    }
                } else {
                    TrialClassification::InfrastructureFailed {
                        cause: InfrastructureCause::EnvironmentOpen,
                        trials: 1,
                    }
                }
            }
            NotRunReason::AdmissionExhausted => TrialClassification::Excluded {
                reason: ExclusionReason::AdmissionExhausted,
            },
            NotRunReason::AdmissionRefused => TrialClassification::Excluded {
                reason: ExclusionReason::AdmissionRefused,
            },
            NotRunReason::InvalidEnvironment => TrialClassification::Excluded {
                reason: ExclusionReason::InvalidEnvironment,
            },
            NotRunReason::NoVerifierInput => TrialClassification::Unscored {
                reason: UnscoredReason::NoVerifierInput,
            },
            NotRunReason::VerifierNotApplicable => TrialClassification::Unscored {
                reason: UnscoredReason::VerifierNotApplicable,
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use aiperf_core::model::agent::cancel::CancelSource;
    use aiperf_core::model::agent::limits::AgentCounters;
    use aiperf_core::model::agent::limits::AgentLimitKind;
    use aiperf_core::model::agent::limits::AgentTimeLedger;
    use aiperf_core::model::agent::stop::AgentStopReason;
    use aiperf_core::model::agent::stop::ChildFault;
    use aiperf_core::model::agent::stop::HarnessFaultCode;
    use aiperf_core::model::agent::stop::InfrastructureCause;
    use aiperf_core::model::agent::stop::ProviderFailureClass;
    use aiperf_core::model::agent::trajectory::AgentOutcome;
    use aiperf_core::model::agent::trajectory::BlobRef;

    use super::{
        AdmissionFailure, ExclusionReason, NotRunReason, TrialClassification, UnscoredReason,
        VerificationOutcome, VerifierFailure, classify_trial, classify_verification,
    };
    use crate::model::report::vocabulary::{Authority, FiniteScore};

    fn outcome(stop: AgentStopReason) -> AgentOutcome {
        AgentOutcome {
            stop,
            ledger: AgentTimeLedger::default(),
            counters: AgentCounters::default(),
            trajectory: None,
            submit_call: None,
            child_fault: None,
        }
    }

    #[test]
    fn proven_clean_admission_is_excluded_without_infrastructure_retry_authority() {
        for (wire, cause, reason) in [
            (
                "exhausted",
                AdmissionFailure::Exhausted,
                ExclusionReason::AdmissionExhausted,
            ),
            (
                "refused",
                AdmissionFailure::Refused,
                ExclusionReason::AdmissionRefused,
            ),
        ] {
            assert_eq!(
                serde_json::from_str::<AdmissionFailure>(&format!("\"{wire}\"")).unwrap(),
                cause
            );
            assert!(
                serde_json::from_str::<AdmissionFailure>(&format!("{{\"{wire}\":null}}")).is_err()
            );
            let verification = VerificationOutcome::NotRun {
                reason: cause.into(),
            };
            for agent in [None, Some(outcome(AgentStopReason::Submitted))] {
                assert_eq!(
                    classify_trial(agent.as_ref(), &verification),
                    TrialClassification::Excluded { reason }
                );
            }
        }
        assert!(serde_json::from_str::<AdmissionFailure>("\"quota diagnostic\"").is_err());
    }

    fn outcome_with_fault(stop: AgentStopReason, fault: ChildFault) -> AgentOutcome {
        AgentOutcome {
            child_fault: Some(fault),
            ..outcome(stop)
        }
    }

    fn verified(reward: f64, authority: Authority) -> VerificationOutcome {
        VerificationOutcome::Verified {
            reward: FiniteScore::try_from(reward).expect("finite reward"),
            authority,
            report: Some(BlobRef::Stored {
                blob_seq: 0,
                len: 12,
            }),
        }
    }

    fn scored(passed: bool, authority: Authority) -> TrialClassification {
        TrialClassification::Scored { passed, authority }
    }

    fn infrastructure(cause: InfrastructureCause) -> TrialClassification {
        TrialClassification::InfrastructureFailed { cause, trials: 1 }
    }

    /// `Unavailable` is never `Scored` — and neither are the other
    /// non-attributable provider classes, whatever the verification axis
    /// claims.
    #[test]
    fn unavailable_provider_stop_is_never_scored() {
        for class in [
            ProviderFailureClass::Unavailable,
            ProviderFailureClass::RateLimitExhausted,
            ProviderFailureClass::Malformed,
            ProviderFailureClass::Auth,
            ProviderFailureClass::ModelNotFound,
            ProviderFailureClass::RequestRejected,
        ] {
            let agent = Some(outcome(AgentStopReason::ProviderFailed { class }));
            for verification in [
                verified(1.0, Authority::AiperfVerified),
                VerificationOutcome::VerifierFailed {
                    failure: VerifierFailure::ContainerLost,
                },
                VerificationOutcome::NotRun {
                    reason: NotRunReason::NoVerifierInput,
                },
            ] {
                assert_eq!(
                    classify_trial(agent.as_ref(), &verification),
                    TrialClassification::Excluded {
                        reason: ExclusionReason::InvalidMeasurement,
                    },
                    "{class:?} must exclude, never score"
                );
            }
        }
    }

    /// A limit stop is verified and scored; reward 0 and partial rewards
    /// are retained scores, and only the full binary reward passes.
    #[test]
    fn limit_stop_is_verified_and_scored() {
        for limit in [
            AgentLimitKind::ModelCalls,
            AgentLimitKind::HistoryBytes,
            AgentLimitKind::WallTime,
        ] {
            let agent = outcome(AgentStopReason::Limit { limit });
            assert_eq!(
                classify_trial(Some(&agent), &verified(1.0, Authority::AiperfVerified)),
                scored(true, Authority::AiperfVerified),
            );
            assert_eq!(
                classify_trial(Some(&agent), &verified(0.0, Authority::HarborReported)),
                scored(false, Authority::HarborReported),
            );
            assert_eq!(
                classify_trial(Some(&agent), &verified(0.75, Authority::AiperfVerified)),
                scored(false, Authority::AiperfVerified),
            );
        }
        // The other verifiable stops score identically.
        for stop in [
            AgentStopReason::Submitted,
            AgentStopReason::ContextOverflow,
            AgentStopReason::FormatErrors { consecutive: 3 },
            AgentStopReason::ProviderFailed {
                class: ProviderFailureClass::Refused,
            },
        ] {
            let agent = outcome(stop);
            assert_eq!(
                classify_trial(Some(&agent), &verified(1.0, Authority::AiperfVerified)),
                scored(true, Authority::AiperfVerified),
            );
        }
    }

    /// For a verifiable stop or no agent outcome, a verifier failure is
    /// `InfrastructureFailed`, never scored (a non-verifiable stop dominates;
    /// see the module's precedence rule).
    #[test]
    fn verifier_failure_is_infrastructure_failed_never_scored() {
        for (failure, cause) in [
            (
                VerifierFailure::EnvironmentOpen,
                InfrastructureCause::EnvironmentOpen,
            ),
            (
                VerifierFailure::ContainerLost,
                InfrastructureCause::ContainerLost,
            ),
            (
                VerifierFailure::EvidenceStorage,
                InfrastructureCause::TrajectoryStorage,
            ),
            (
                VerifierFailure::FreezeFailed,
                InfrastructureCause::FreezeFailed,
            ),
        ] {
            let verification = VerificationOutcome::VerifierFailed { failure };
            for agent in [
                None,
                Some(outcome(AgentStopReason::Submitted)),
                Some(outcome(AgentStopReason::Limit {
                    limit: AgentLimitKind::WallTime,
                })),
            ] {
                assert_eq!(
                    classify_trial(agent.as_ref(), &verification),
                    infrastructure(cause)
                );
            }
        }
    }

    /// A valid environment and a finished agent with no
    /// model-attributable verifier input is `Unscored{NoVerifierInput}`.
    #[test]
    fn valid_unscored_maps_to_unscored_no_verifier_input() {
        let verification = VerificationOutcome::NotRun {
            reason: NotRunReason::NoVerifierInput,
        };
        for stop in [
            AgentStopReason::Limit {
                limit: AgentLimitKind::ModelCalls,
            },
            AgentStopReason::Limit {
                limit: AgentLimitKind::WallTime,
            },
            AgentStopReason::Submitted,
        ] {
            let agent = outcome(stop);
            assert_eq!(
                classify_trial(Some(&agent), &verification),
                TrialClassification::Unscored {
                    reason: UnscoredReason::NoVerifierInput,
                },
            );
        }
        assert_eq!(
            classify_trial(None, &verification),
            TrialClassification::Unscored {
                reason: UnscoredReason::NoVerifierInput,
            },
        );
    }

    /// Post-terminal evidence that the environment cannot support
    /// attribution excludes the trial — never retried, never scored.
    #[test]
    fn invalid_environment_maps_to_excluded() {
        let verification = VerificationOutcome::NotRun {
            reason: NotRunReason::InvalidEnvironment,
        };
        let agent = outcome(AgentStopReason::Limit {
            limit: AgentLimitKind::ModelCalls,
        });
        assert_eq!(
            classify_trial(Some(&agent), &verification),
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidEnvironment,
            },
        );
        assert_eq!(
            classify_trial(None, &verification),
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidEnvironment,
            },
        );
    }

    /// An unproven termination (`SandboxLost`) is the retryable container
    /// loss, and a claimed verification cannot launder it into a score.
    #[test]
    fn container_lost_maps_to_infrastructure_failed() {
        let agent = outcome(AgentStopReason::SandboxLost);
        for verification in [
            verified(1.0, Authority::AiperfVerified),
            VerificationOutcome::NotRun {
                reason: NotRunReason::NoVerifierInput,
            },
        ] {
            assert_eq!(
                classify_trial(Some(&agent), &verification),
                infrastructure(InfrastructureCause::ContainerLost)
            );
        }
    }

    /// A cancelled trial is excluded — never scored, never retried,
    /// whatever the verification axis claims.
    #[test]
    fn cancelled_is_excluded_never_scored() {
        for source in [CancelSource::Operator, CancelSource::PhaseEnd] {
            let agent = outcome(AgentStopReason::Cancelled { source });
            for verification in [
                verified(1.0, Authority::AiperfVerified),
                VerificationOutcome::VerifierFailed {
                    failure: VerifierFailure::ContainerLost,
                },
                VerificationOutcome::NotRun {
                    reason: NotRunReason::VerifierNotApplicable,
                },
            ] {
                assert_eq!(
                    classify_trial(Some(&agent), &verification),
                    TrialClassification::Excluded {
                        reason: ExclusionReason::Cancelled,
                    },
                );
            }
        }
    }

    /// The pin: a delegated child's infrastructure death classifies
    /// DIFFERENTLY from a child's ordinary finish. Both sessions end the root
    /// `Submitted` with a verified reward on the table; the fault-free trial
    /// scores, and the faulted one takes the fault's class instead — the same
    /// class the root's own identical stop would produce.
    #[test]
    fn a_child_infrastructure_death_dominates_the_verification_axis() {
        let verified_full = verified(1.0, Authority::AiperfVerified);
        // The control: no child fault, the verified submission scores.
        let agent = outcome(AgentStopReason::Submitted);
        assert_eq!(
            classify_trial(Some(&agent), &verified_full),
            scored(true, Authority::AiperfVerified),
        );
        // A child's provider death excludes the trial with invalid
        // measurement evidence, exactly like the root's own provider stop.
        for class in [
            ProviderFailureClass::Unavailable,
            ProviderFailureClass::RateLimitExhausted,
            ProviderFailureClass::Malformed,
            ProviderFailureClass::Auth,
            ProviderFailureClass::ModelNotFound,
            ProviderFailureClass::RequestRejected,
        ] {
            let agent = outcome_with_fault(
                AgentStopReason::Submitted,
                ChildFault::ProviderFailed { class },
            );
            assert_eq!(
                classify_trial(Some(&agent), &verified_full),
                TrialClassification::Excluded {
                    reason: ExclusionReason::InvalidMeasurement,
                },
                "a child {class:?} death must never score"
            );
        }
        // A child's harness fault passes through as the invariant break it
        // is, with the trajectory-writer split into storage infrastructure.
        let agent = outcome_with_fault(
            AgentStopReason::Submitted,
            ChildFault::HarnessFault {
                code: HarnessFaultCode::SettlementLost,
            },
        );
        assert_eq!(
            classify_trial(Some(&agent), &verified_full),
            TrialClassification::HarnessFault {
                code: HarnessFaultCode::SettlementLost,
            },
        );
        let agent = outcome_with_fault(
            AgentStopReason::Submitted,
            ChildFault::HarnessFault {
                code: HarnessFaultCode::TrajectoryWrite,
            },
        );
        assert_eq!(
            classify_trial(Some(&agent), &verified_full),
            infrastructure(InfrastructureCause::TrajectoryStorage),
        );
    }

    /// The child fault dominates every verifiable root stop and every
    /// verification claim — but the root's own non-verifiable stop (its own
    /// terminal evidence) still wins over the subtree's.
    #[test]
    fn a_child_fault_yields_only_to_the_roots_own_terminal() {
        let fault = ChildFault::ProviderFailed {
            class: ProviderFailureClass::Unavailable,
        };
        let verifiable = [
            AgentStopReason::Submitted,
            AgentStopReason::Limit {
                limit: AgentLimitKind::WallTime,
            },
            AgentStopReason::ContextOverflow,
            AgentStopReason::FormatErrors { consecutive: 2 },
            AgentStopReason::ProviderFailed {
                class: ProviderFailureClass::Refused,
            },
        ];
        for stop in verifiable {
            for verification in [
                verified(1.0, Authority::AiperfVerified),
                VerificationOutcome::VerifierFailed {
                    failure: VerifierFailure::ContainerLost,
                },
                VerificationOutcome::NotRun {
                    reason: NotRunReason::NoVerifierInput,
                },
            ] {
                let agent = outcome_with_fault(stop, fault);
                assert_eq!(
                    classify_trial(Some(&agent), &verification),
                    TrialClassification::Excluded {
                        reason: ExclusionReason::InvalidMeasurement,
                    },
                    "the child fault dominates {stop:?} x {verification:?}"
                );
                // The harness-fault variant dominates identically.
                let agent = outcome_with_fault(
                    stop,
                    ChildFault::HarnessFault {
                        code: HarnessFaultCode::SettlementLost,
                    },
                );
                assert_eq!(
                    classify_trial(Some(&agent), &verification),
                    TrialClassification::HarnessFault {
                        code: HarnessFaultCode::SettlementLost,
                    },
                    "the child harness fault dominates {stop:?} x {verification:?}"
                );
            }
        }
        // The root's own non-verifiable terminal outranks the subtree fault.
        let agent = outcome_with_fault(AgentStopReason::SandboxLost, fault);
        assert_eq!(
            classify_trial(Some(&agent), &verified(1.0, Authority::AiperfVerified)),
            infrastructure(InfrastructureCause::ContainerLost),
        );
        let agent = outcome_with_fault(
            AgentStopReason::Cancelled {
                source: CancelSource::Operator,
            },
            fault,
        );
        assert_eq!(
            classify_trial(Some(&agent), &verified(1.0, Authority::AiperfVerified)),
            TrialClassification::Excluded {
                reason: ExclusionReason::Cancelled,
            },
        );
        let agent = outcome_with_fault(
            AgentStopReason::HarnessFault {
                code: HarnessFaultCode::UnsupportedTool,
            },
            fault,
        );
        assert_eq!(
            classify_trial(Some(&agent), &verified(1.0, Authority::AiperfVerified)),
            TrialClassification::HarnessFault {
                code: HarnessFaultCode::UnsupportedTool,
            },
        );
    }

    /// The harness-fault split: a trajectory-writer I/O error classifies as
    /// the storage infrastructure failure it is; every other harness fault
    /// code passes through as a genuine invariant break.
    #[test]
    fn harness_fault_splits_trajectory_write_from_invariant_breaks() {
        let agent = outcome(AgentStopReason::HarnessFault {
            code: HarnessFaultCode::TrajectoryWrite,
        });
        assert_eq!(
            classify_trial(Some(&agent), &verified(1.0, Authority::AiperfVerified)),
            infrastructure(InfrastructureCause::TrajectoryStorage),
        );
        for code in [
            HarnessFaultCode::SettlementLost,
            HarnessFaultCode::RetireAccounting,
            HarnessFaultCode::UnexpectedRefusal,
            HarnessFaultCode::UnsupportedTool,
        ] {
            let agent = outcome(AgentStopReason::HarnessFault { code });
            assert_eq!(
                classify_trial(Some(&agent), &verified(1.0, Authority::AiperfVerified)),
                TrialClassification::HarnessFault { code },
            );
        }
    }

    /// An oracle trial (`agent` is `None`: the task's solution ran through
    /// the same freeze → verify path) scores like any verified trial.
    #[test]
    fn oracle_attempt_scores_without_agent() {
        assert_eq!(
            classify_trial(None, &verified(1.0, Authority::AiperfVerified)),
            scored(true, Authority::AiperfVerified),
        );
        assert_eq!(
            classify_trial(None, &verified(0.0, Authority::HarborReported)),
            scored(false, Authority::HarborReported),
        );
    }

    /// A claimed verification with no established score authority is
    /// untrustworthy verifier evidence: excluded, never scored.
    #[test]
    fn verified_without_authority_is_excluded() {
        let agent = outcome(AgentStopReason::Submitted);
        assert_eq!(
            classify_trial(Some(&agent), &verified(1.0, Authority::Unverified)),
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidVerifier,
            },
        );
    }

    /// A task with no verifier is unscored, counted separately from excluded
    /// trials, for both agent and oracle executions.
    #[test]
    fn verifier_not_applicable_is_unscored() {
        let verification = VerificationOutcome::NotRun {
            reason: NotRunReason::VerifierNotApplicable,
        };
        let agent = outcome(AgentStopReason::Submitted);
        assert_eq!(
            classify_trial(Some(&agent), &verification),
            TrialClassification::Unscored {
                reason: UnscoredReason::VerifierNotApplicable,
            },
        );
        assert_eq!(
            classify_trial(None, &verification),
            TrialClassification::Unscored {
                reason: UnscoredReason::VerifierNotApplicable,
            },
        );
    }

    /// The transient environment-open failure: no agent outcome exists, so
    /// the trial is the retryable `InfrastructureFailed{EnvironmentOpen}`.
    /// An agent outcome contradicts "never opened" and fails closed to the
    /// exclusion row instead of scoring or retrying.
    #[test]
    fn environment_open_needs_no_agent_to_be_infrastructure() {
        let verification = VerificationOutcome::NotRun {
            reason: NotRunReason::EnvironmentOpen,
        };
        assert_eq!(
            classify_trial(None, &verification),
            infrastructure(InfrastructureCause::EnvironmentOpen),
        );
        let agent = outcome(AgentStopReason::Submitted);
        assert_eq!(
            classify_trial(Some(&agent), &verification),
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidEnvironment,
            },
        );
    }

    /// Exhaustiveness: every stop × verification combination classifies
    /// without panicking; only verifiable stops and established-authority
    /// verifications can score.
    #[test]
    fn classify_trial_is_total_over_the_input_space() {
        let stops = [
            AgentStopReason::Submitted,
            AgentStopReason::Limit {
                limit: AgentLimitKind::WallTime,
            },
            AgentStopReason::ContextOverflow,
            AgentStopReason::FormatErrors { consecutive: 2 },
            AgentStopReason::ProviderFailed {
                class: ProviderFailureClass::Unavailable,
            },
            AgentStopReason::ProviderFailed {
                class: ProviderFailureClass::Refused,
            },
            AgentStopReason::SandboxLost,
            AgentStopReason::Cancelled {
                source: CancelSource::Operator,
            },
            AgentStopReason::HarnessFault {
                code: HarnessFaultCode::SettlementLost,
            },
            AgentStopReason::HarnessFault {
                code: HarnessFaultCode::TrajectoryWrite,
            },
        ];
        let verifications = [
            VerificationOutcome::NoReward,
            verified(0.0, Authority::AiperfVerified),
            verified(1.0, Authority::HarborReported),
            verified(1.0, Authority::Unverified),
            VerificationOutcome::VerifierFailed {
                failure: VerifierFailure::EvidenceStorage,
            },
            VerificationOutcome::NotRun {
                reason: NotRunReason::EnvironmentOpen,
            },
            VerificationOutcome::NotRun {
                reason: NotRunReason::InvalidEnvironment,
            },
            VerificationOutcome::NotRun {
                reason: NotRunReason::NoVerifierInput,
            },
            VerificationOutcome::NotRun {
                reason: NotRunReason::VerifierNotApplicable,
            },
        ];
        for stop in stops {
            for verification in verifications {
                let agent = outcome(stop);
                let classification = classify_trial(Some(&agent), &verification);
                if matches!(classification, TrialClassification::Scored { .. }) {
                    assert!(
                        stop.needs_verification(),
                        "only a verifiable stop can score: {stop:?}"
                    );
                    assert!(
                        matches!(
                            verification,
                            VerificationOutcome::Verified { authority, .. }
                                if authority != Authority::Unverified
                        ),
                        "a score requires a verified reward with an established authority"
                    );
                }
            }
        }
        // Oracle trials (no agent outcome) score only on an
        // established-authority verification.
        for verification in verifications {
            let classification = classify_trial(None, &verification);
            if matches!(classification, TrialClassification::Scored { .. }) {
                assert!(matches!(
                    verification,
                    VerificationOutcome::Verified { authority, .. }
                        if authority != Authority::Unverified
                ));
            }
        }
        // A carried child fault makes every stop x verification combination
        // unscoreable: the trial ran on broken infrastructure.
        for stop in stops {
            for verification in verifications {
                let agent = outcome_with_fault(
                    stop,
                    ChildFault::ProviderFailed {
                        class: ProviderFailureClass::Unavailable,
                    },
                );
                assert!(
                    !matches!(
                        classify_trial(Some(&agent), &verification),
                        TrialClassification::Scored { .. }
                    ),
                    "a child fault forbids a score: {stop:?} x {verification:?}"
                );
            }
        }
    }

    /// The wire shapes are canonical: internally tagged `kind`, snake_case
    /// variants, unknown members and variants refused.
    #[test]
    fn classification_wire_shapes_are_canonical_and_strict() {
        let cases = [
            (
                scored(true, Authority::AiperfVerified),
                r#"{"kind":"scored","passed":true,"authority":"aiperf_verified"}"#,
            ),
            (
                scored(false, Authority::HarborReported),
                r#"{"kind":"scored","passed":false,"authority":"harbor_reported"}"#,
            ),
            (
                TrialClassification::Excluded {
                    reason: ExclusionReason::InvalidEnvironment,
                },
                r#"{"kind":"excluded","reason":"invalid_environment"}"#,
            ),
            (
                TrialClassification::Unscored {
                    reason: UnscoredReason::NoVerifierInput,
                },
                r#"{"kind":"unscored","reason":"no_verifier_input"}"#,
            ),
            (
                infrastructure(InfrastructureCause::ContainerLost),
                r#"{"kind":"infrastructure_failed","cause":"container_lost","trials":1}"#,
            ),
            (
                TrialClassification::HarnessFault {
                    code: HarnessFaultCode::UnsupportedTool,
                },
                r#"{"kind":"harness_fault","code":"unsupported_tool"}"#,
            ),
        ];
        for (classification, wire) in cases {
            assert_eq!(serde_json::to_string(&classification).unwrap(), wire);
            assert_eq!(
                serde_json::from_str::<TrialClassification>(wire).unwrap(),
                classification,
            );
        }
        for forged in [
            r#"{"kind":"scored","passed":true,"authority":"aiperf_verified","extra":1}"#,
            r#"{"kind":"exploded","reason":"invalid_environment"}"#,
            r#"{"kind":"excluded","reason":"not_a_reason"}"#,
            r#"{"kind":"excluded","reason":{"invalid_environment":null}}"#,
            r#"{"kind":"unscored","reason":{"no_verifier_input":null}}"#,
            r#"{"kind":"infrastructure_failed","cause":{"container_lost":null},"trials":1}"#,
            r#"{"kind":"harness_fault","code":{"unsupported_tool":null}}"#,
        ] {
            assert!(serde_json::from_str::<TrialClassification>(forged).is_err());
        }
    }

    /// The verification-outcome wire shapes are canonical and strict.
    #[test]
    fn verification_outcome_wire_shapes_are_canonical_and_strict() {
        let cases = [
            (
                verified(0.75, Authority::AiperfVerified),
                r#"{"kind":"verified","reward":0.75,"authority":"aiperf_verified","report":{"stored":{"blob_seq":0,"len":12}}}"#,
            ),
            (
                VerificationOutcome::VerifierFailed {
                    failure: VerifierFailure::EvidenceStorage,
                },
                r#"{"kind":"verifier_failed","failure":"evidence_storage"}"#,
            ),
            (
                VerificationOutcome::NotRun {
                    reason: NotRunReason::NoVerifierInput,
                },
                r#"{"kind":"not_run","reason":"no_verifier_input"}"#,
            ),
        ];
        for (outcome, wire) in cases {
            assert_eq!(serde_json::to_string(&outcome).unwrap(), wire);
            assert_eq!(
                serde_json::from_str::<VerificationOutcome>(wire).unwrap(),
                outcome,
            );
        }
        for forged in [
            r#"{"kind":"verified","reward":1.0,"authority":"aiperf_verified","report":{"stored":{"blob_seq":0,"len":12}},"extra":1}"#,
            r#"{"kind":"verifier_failed","failure":"not_a_failure"}"#,
            r#"{"kind":"not_run","reason":"not_a_reason"}"#,
            r#"{"kind":"verifier_failed","failure":{"evidence_storage":null}}"#,
            r#"{"kind":"not_run","reason":{"no_verifier_input":null}}"#,
        ] {
            assert!(serde_json::from_str::<VerificationOutcome>(forged).is_err());
        }
    }

    /// The four reason/failure enums admit only their canonical string forms:
    /// the derived `{"variant": null}` object shape and unknown names are
    /// rejected, directly and nested inside the enclosing contracts.
    #[test]
    fn unit_enums_admit_only_canonical_strings() {
        for (wire, variant) in [
            ("environment_open", NotRunReason::EnvironmentOpen),
            ("invalid_environment", NotRunReason::InvalidEnvironment),
            ("no_verifier_input", NotRunReason::NoVerifierInput),
            (
                "verifier_not_applicable",
                NotRunReason::VerifierNotApplicable,
            ),
        ] {
            assert_eq!(
                serde_json::from_str::<NotRunReason>(&format!("\"{wire}\"")).unwrap(),
                variant
            );
            assert!(serde_json::from_str::<NotRunReason>(&format!("{{\"{wire}\":null}}")).is_err());
        }
        for (wire, variant) in [
            ("environment_open", VerifierFailure::EnvironmentOpen),
            ("container_lost", VerifierFailure::ContainerLost),
            ("evidence_storage", VerifierFailure::EvidenceStorage),
            ("freeze_failed", VerifierFailure::FreezeFailed),
        ] {
            assert_eq!(
                serde_json::from_str::<VerifierFailure>(&format!("\"{wire}\"")).unwrap(),
                variant
            );
            assert!(
                serde_json::from_str::<VerifierFailure>(&format!("{{\"{wire}\":null}}")).is_err()
            );
        }
        for (wire, variant) in [
            ("invalid_source", ExclusionReason::InvalidSource),
            ("invalid_environment", ExclusionReason::InvalidEnvironment),
            ("invalid_measurement", ExclusionReason::InvalidMeasurement),
            ("invalid_protocol", ExclusionReason::InvalidProtocol),
            ("invalid_verifier", ExclusionReason::InvalidVerifier),
            ("cancelled", ExclusionReason::Cancelled),
        ] {
            assert_eq!(
                serde_json::from_str::<ExclusionReason>(&format!("\"{wire}\"")).unwrap(),
                variant
            );
            assert!(
                serde_json::from_str::<ExclusionReason>(&format!("{{\"{wire}\":null}}")).is_err()
            );
        }
        for (wire, variant) in [
            ("no_verifier_input", UnscoredReason::NoVerifierInput),
            (
                "verifier_not_applicable",
                UnscoredReason::VerifierNotApplicable,
            ),
        ] {
            assert_eq!(
                serde_json::from_str::<UnscoredReason>(&format!("\"{wire}\"")).unwrap(),
                variant
            );
            assert!(
                serde_json::from_str::<UnscoredReason>(&format!("{{\"{wire}\":null}}")).is_err()
            );
        }
        for (wire, variant) in [
            ("environment_open", InfrastructureCause::EnvironmentOpen),
            ("container_lost", InfrastructureCause::ContainerLost),
            ("trajectory_storage", InfrastructureCause::TrajectoryStorage),
            ("freeze_failed", InfrastructureCause::FreezeFailed),
        ] {
            assert_eq!(
                serde_json::from_str::<InfrastructureCause>(&format!("\"{wire}\"")).unwrap(),
                variant
            );
        }
    }

    #[test]
    fn verification_axis_requires_explicit_execution_presence() {
        let verification = VerificationOutcome::NotRun {
            reason: NotRunReason::EnvironmentOpen,
        };
        assert_eq!(
            classify_verification(false, &verification),
            infrastructure(InfrastructureCause::EnvironmentOpen),
        );
        assert_eq!(
            classify_verification(true, &verification),
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidEnvironment,
            },
        );
    }
    #[test]
    fn verification_axis_never_promotes_unverified_reward() {
        assert_eq!(
            classify_verification(true, &verified(1.0, Authority::Unverified)),
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidVerifier,
            },
        );
    }
}
