// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native execution failures, their phases and producer-classified trial causes.

use std::{
    fmt::{self, Display, Formatter},
    time::Duration,
};

use crate::model::report::vocabulary::CauseCode;

/// A capability that an agent contract requires from its sandbox provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentCapability {
    /// The base workspace cannot be modified by an agent branch.
    ReadOnlyBase,
    /// Branches receive an isolated copy-on-write workspace.
    OverlayWorkspace,
}

/// An evaluation phase that owns a sandbox command timeout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalExecutionPhase {
    /// Readiness validation before the task agent is allowed to run.
    Healthcheck,
    /// The externally supplied agent command.
    Agent,
    /// A final service-evidence collection command.
    CollectionHook,
    /// The task-supplied verifier command.
    Verifier,
    /// Post-trial Docker resource removal, never verifier evidence.
    Cleanup,
}

impl Display for EvalExecutionPhase {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Healthcheck => formatter.write_str("healthcheck"),
            Self::Agent => formatter.write_str("agent"),
            Self::CollectionHook => formatter.write_str("collection hook"),
            Self::Verifier => formatter.write_str("verifier"),
            Self::Cleanup => formatter.write_str("cleanup"),
        }
    }
}

/// Producer-classified trial failure without a caller-provided score.
#[derive(Clone, PartialEq, Eq)]
pub struct ClassifiedTrialFailure {
    cause: CauseCode,
    reason: String,
    /// Task-private bounded redacted provider diagnostic (for example a Docker
    /// build's stderr tail). It is NOT part of `reason`, `Display`, or `Debug`
    /// and is never serialized: only the trial layer may persist it, and only
    /// into trial-private artifacts — the global log and the public record
    /// keep the content-free reason.
    diagnostic: Option<String>,
}

impl ClassifiedTrialFailure {
    /// Classifies a trial failure with a content-free cause and public reason.
    pub fn new(cause: CauseCode, reason: impl Into<String>) -> Self {
        Self {
            cause,
            reason: reason.into(),
            diagnostic: None,
        }
    }

    /// Attaches the task-private bounded redacted provider diagnostic. The
    /// caller owns the bound and the redaction; this carrier only keeps the
    /// value off every public surface.
    pub fn with_task_private_diagnostic(mut self, diagnostic: impl Into<String>) -> Self {
        let diagnostic = diagnostic.into();
        self.diagnostic = (!diagnostic.trim().is_empty()).then_some(diagnostic);
        self
    }

    /// Returns the content-free cause established at the producer seam.
    pub const fn cause(&self) -> CauseCode {
        self.cause
    }

    /// The task-private bounded redacted provider diagnostic, when the
    /// producer retained one. Never format this into shared logs or records.
    pub fn task_private_diagnostic(&self) -> Option<&str> {
        self.diagnostic.as_deref()
    }
}

impl fmt::Debug for ClassifiedTrialFailure {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        // The task-private diagnostic never leaves through Debug: nested
        // errors (`CleanupFailure`, trace `?error` sites) format their inner
        // classified failure with it.
        formatter
            .debug_struct("ClassifiedTrialFailure")
            .field("cause", &self.cause)
            .field("reason", &self.reason)
            .field(
                "diagnostic",
                &self.diagnostic.as_ref().map(|_| "<task-private>"),
            )
            .finish()
    }
}

/// Failed native sandbox validation or capability preflight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalExecutionError {
    /// A sandbox recipe lacked a required immutable field.
    InvalidRecipe(&'static str),
    /// A synchronous sandbox operation was invoked from an incompatible async runtime.
    RuntimeContext(&'static str),
    /// The selected provider cannot honor a required contract capability.
    MissingCapability(AgentCapability),
    /// The selected provider cannot enforce an authored benchmark requirement.
    UnsupportedEnforcement(&'static str),
    /// The selected executor has not yet implemented explicit benchmark steps.
    UnsupportedMultiStep,
    /// A declared host-secret reference could not be resolved for the active phase.
    MissingSecret(String),
    /// The task environment did not become ready before its agent phase.
    Unhealthy(String),
    /// Declared artifact or optional verifier reward does not exist at its source path.
    ArtifactNotFound(String),
    /// Declared task artifacts could not be collected safely.
    ArtifactCollection(String),
    /// Bounded Docker provider output exceeded its byte cap before a reader was returned.
    BoundedOutputTooLarge,
    /// A declared service collection hook failed.
    CollectionHook {
        /// The service whose collection command failed.
        service: String,
        /// The redacted provider failure reason.
        reason: String,
    },
    /// An immutable workspace or artifact identity was invalid.
    InvalidWorkspace(String),
    /// The requested local process command was not a nonempty argv.
    InvalidCommand,
    /// Materializing an immutable package into a local sandbox failed.
    Materialization(String),
    /// Starting a local sandbox process failed.
    ProcessSpawn(String),
    /// A local sandbox process returned a non-success status.
    ProcessFailure(String),
    /// A registry refused image preparation with HTTP 429; diagnostics contain no credentials.
    RegistryRateLimited {
        /// Retry-After seconds explicitly reported by the registry/CLI, when available.
        retry_after_seconds: Option<u64>,
    },
    /// The operator's shutdown signal cancelled a bounded provider wait; the
    /// CLI client was stopped and reaped. Never a task or trial failure.
    Cancelled,
    /// Verifier execution or required reward evidence failed at a known phase.
    VerifierProcessFailure {
        /// Fixed, content-free verifier operation name.
        stage: &'static str,
    },
    /// A verifier exited nonzero without producing a valid finite reward.
    VerifierFailed {
        /// The verifier process exit status.
        exit_status: i32,
        /// The redacted verifier failure reason.
        reason: String,
    },
    /// Rust-owned NativeGraph model execution failed before verifier collection.
    NativeGraphModel(String),
    /// A trial producer established a stable failure cause before formatting diagnostics.
    ClassifiedTrial(ClassifiedTrialFailure),
    /// An interrupted callback later completed with an independent execution/evidence failure.
    CallbackCompletion {
        /// The original callback interruption or execution failure.
        primary: Box<Self>,
        /// The original retained callback owner's later outcome, not a cleanup failure.
        completion: Box<Self>,
    },
    /// Required evidence or reporting failed independently of resource retirement.
    RequiredReportFailure {
        /// The original required-report error, retained for private diagnosis.
        source: Box<Self>,
    },
    /// Both a trial phase and its environment cleanup failed; neither cause is discarded.
    CleanupFailure {
        /// The original trial-phase failure.
        primary: Box<Self>,
        /// The subsequent environment cleanup failure.
        cleanup: Box<Self>,
    },
    /// Post-trial resource removal could not be confirmed; never a trial outcome.
    PostTrialCleanupUncertain {
        /// The original cleanup failure retained for private diagnosis.
        source: Box<Self>,
    },
    /// A phase exceeded its configured execution limit after its container was removed.
    Timeout {
        /// The command phase that exceeded its limit.
        phase: EvalExecutionPhase,
        /// The configured execution limit.
        timeout: Duration,
    },
    /// Explicit removal of a timed-out container could not be verified.
    ContainerTeardown {
        /// The container that may still be running.
        container: String,
        /// The failed Docker operation.
        reason: String,
    },
    /// The Docker exec client could not be conclusively terminated after its container ended.
    TerminalUncertainty {
        /// The timed-out command phase.
        phase: EvalExecutionPhase,
        /// The removed container that owned the phase.
        container: String,
        /// The unresolved host-client operation.
        reason: String,
    },
}

impl EvalExecutionError {
    /// Returns a cause only when the producing boundary retained its typed evidence.
    pub fn classified_trial_cause(&self) -> Option<CauseCode> {
        match self {
            Self::ClassifiedTrial(failure) => Some(failure.cause()),
            // Keep the typed retry hint intact on the shared image-build seam;
            // trials still classify the same build failure without flattening it.
            Self::RegistryRateLimited { .. } => Some(CauseCode::EnvironmentBuildFailed),
            Self::VerifierFailed { .. } | Self::VerifierProcessFailure { .. } => {
                Some(CauseCode::VerifierFailed)
            }
            Self::ContainerTeardown { .. } | Self::TerminalUncertainty { .. } => {
                Some(CauseCode::ContainerLost)
            }
            Self::Timeout {
                phase: EvalExecutionPhase::Verifier,
                ..
            } => Some(CauseCode::VerifierFailed),
            Self::CallbackCompletion {
                primary,
                completion,
            } if !primary.has_fatal_invariant() && !completion.has_fatal_invariant() => {
                primary.classified_trial_cause()
            }
            // A typed trial cannot hide a fatal identity or preflight failure in cleanup.
            Self::CleanupFailure { primary, cleanup } if !cleanup.has_fatal_invariant() => primary
                .classified_trial_cause()
                .map(|_| CauseCode::UnclassifiedFailure),
            _ => None,
        }
    }

    fn has_fatal_invariant(&self) -> bool {
        match self {
            Self::InvalidRecipe(_)
            | Self::RuntimeContext(_)
            | Self::MissingCapability(_)
            | Self::UnsupportedEnforcement(_)
            | Self::UnsupportedMultiStep
            | Self::MissingSecret(_)
            | Self::InvalidWorkspace(_)
            | Self::InvalidCommand
            | Self::Materialization(_)
            | Self::RequiredReportFailure { .. }
            | Self::PostTrialCleanupUncertain { .. }
            | Self::Timeout {
                phase: EvalExecutionPhase::Cleanup,
                ..
            } => true,
            Self::CallbackCompletion {
                primary,
                completion,
            } => primary.has_fatal_invariant() || completion.has_fatal_invariant(),
            Self::CleanupFailure { primary, cleanup } => {
                primary.has_fatal_invariant() || cleanup.has_fatal_invariant()
            }
            _ => false,
        }
    }
}

impl Display for EvalExecutionError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRecipe(field) => write!(formatter, "invalid sandbox recipe {field}"),
            Self::RuntimeContext(operation) => {
                write!(formatter, "invalid runtime context for {operation}")
            }
            Self::MissingCapability(capability) => {
                write!(formatter, "missing sandbox capability {capability:?}")
            }
            Self::UnsupportedEnforcement(requirement) => {
                write!(
                    formatter,
                    "provider cannot enforce benchmark requirement {requirement}"
                )
            }
            Self::UnsupportedMultiStep => formatter
                .write_str("multi-step benchmark execution is not supported by this executor"),
            Self::MissingSecret(name) => write!(formatter, "missing required secret {name}"),
            Self::Unhealthy(reason) => write!(formatter, "task environment is unhealthy: {reason}"),
            Self::ArtifactNotFound(path) => write!(formatter, "artifact not found: {path}"),
            Self::ArtifactCollection(reason) => {
                write!(formatter, "artifact collection failed: {reason}")
            }
            Self::BoundedOutputTooLarge => {
                formatter.write_str("bounded Docker output exceeds maximum size")
            }
            Self::CollectionHook { service, reason } => {
                write!(
                    formatter,
                    "collection hook failed for service {service:?}: {reason}"
                )
            }
            Self::InvalidWorkspace(reason) => write!(formatter, "invalid workspace {reason}"),
            Self::InvalidCommand => formatter.write_str("sandbox command must be a nonempty argv"),
            Self::Materialization(reason) => {
                write!(formatter, "sandbox materialization failed: {reason}")
            }
            Self::ProcessSpawn(command) => {
                write!(formatter, "failed to start sandbox command {command:?}")
            }
            Self::ProcessFailure(command) => {
                write!(formatter, "sandbox command failed: {command:?}")
            }
            Self::RegistryRateLimited {
                retry_after_seconds,
            } => {
                write!(formatter, "Docker registry rate limit (HTTP 429")?;
                match retry_after_seconds {
                    Some(u64::MAX) => write!(formatter, "; Retry-After could not be parsed")?,
                    Some(seconds) => write!(formatter, "; Retry-After {seconds} seconds")?,
                    None => {}
                }
                write!(
                    formatter,
                    "); docker login or a mirror/pull-through cache raises the limit; reduce dataset.tasks in the eval configuration"
                )
            }
            Self::Cancelled => formatter.write_str("cancelled by operator shutdown signal"),
            Self::VerifierProcessFailure { stage } => {
                write!(formatter, "verifier evidence failed at {stage}")
            }
            Self::VerifierFailed {
                exit_status,
                reason,
            } => write!(
                formatter,
                "verifier exited with status {exit_status}: {reason}"
            ),
            Self::NativeGraphModel(reason) => {
                write!(formatter, "native graph model execution failed: {reason}")
            }
            Self::ClassifiedTrial(failure) => {
                write!(formatter, "trial failed: {}", failure.reason)
            }
            Self::CallbackCompletion {
                primary,
                completion,
            } => {
                write!(
                    formatter,
                    "callback failed: {primary}; retained completion failed: {completion}"
                )
            }
            Self::RequiredReportFailure { source } => {
                write!(formatter, "required report failed: {source}")
            }
            Self::CleanupFailure { primary, cleanup } => {
                write!(
                    formatter,
                    "trial failed: {primary}; cleanup failed: {cleanup}"
                )
            }
            Self::PostTrialCleanupUncertain { .. } => {
                formatter.write_str("post-trial Docker cleanup could not be confirmed")
            }
            Self::Timeout { phase, timeout } => {
                write!(formatter, "{phase} phase timed out after {timeout:?}")
            }
            Self::ContainerTeardown { container, reason } => {
                write!(
                    formatter,
                    "failed to remove timed-out container {container:?}: {reason}"
                )
            }
            Self::TerminalUncertainty {
                phase,
                container,
                reason,
            } => {
                write!(
                    formatter,
                    "{phase} phase terminal state is uncertain after removing container {container:?}: {reason}"
                )
            }
        }
    }
}

impl std::error::Error for EvalExecutionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CallbackCompletion { primary, .. } => Some(primary.as_ref()),
            Self::RequiredReportFailure { source } => Some(source.as_ref()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_private_diagnostic_stays_off_every_public_surface() {
        let failure = ClassifiedTrialFailure::new(
            CauseCode::EnvironmentBuildFailed,
            "Docker task environment build failed",
        )
        .with_task_private_diagnostic("build stderr: token=evidence");
        assert_eq!(failure.cause(), CauseCode::EnvironmentBuildFailed);
        assert_eq!(
            failure.task_private_diagnostic(),
            Some("build stderr: token=evidence")
        );
        let error = EvalExecutionError::ClassifiedTrial(failure);
        assert_eq!(
            error.to_string(),
            "trial failed: Docker task environment build failed"
        );
        assert!(!format!("{error:?}").contains("token=evidence"));
        // A blank diagnostic is absent, so no content-free artifact persists.
        let blank = ClassifiedTrialFailure::new(CauseCode::ProviderFailure, "x")
            .with_task_private_diagnostic("  \n ");
        assert_eq!(blank.task_private_diagnostic(), None);
        // Debug discloses only the diagnostic's PRESENCE (a fixed marker),
        // never its content: None for absent, Some("<task-private>") when held.
        assert!(!format!("{blank:?}").contains("<task-private>"));
        assert!(format!("{error:?}").contains("<task-private>"));
        assert!(!format!("{error:?}").contains("token=evidence"));
    }

    #[test]
    fn only_typed_trial_causes_are_classified() {
        let provider = EvalExecutionError::ClassifiedTrial(ClassifiedTrialFailure::new(
            CauseCode::ProviderFailure,
            "redacted provider failure",
        ));
        assert_eq!(
            provider.classified_trial_cause(),
            Some(CauseCode::ProviderFailure)
        );
        assert_eq!(
            EvalExecutionError::NativeGraphModel("provider failure".to_owned())
                .classified_trial_cause(),
            None,
            "error text cannot establish provider provenance"
        );
        assert_eq!(
            EvalExecutionError::ProcessFailure("verifier failed".to_owned())
                .classified_trial_cause(),
            None,
            "generic process text cannot establish verifier provenance"
        );
        let verifier = EvalExecutionError::VerifierProcessFailure {
            stage: "reward archive",
        };
        assert_eq!(
            verifier.classified_trial_cause(),
            Some(CauseCode::VerifierFailed)
        );
        assert_eq!(
            verifier.to_string(),
            "verifier evidence failed at reward archive"
        );
        assert_eq!(
            EvalExecutionError::InvalidWorkspace("identity mismatch".to_owned())
                .classified_trial_cause(),
            None,
            "identity violations remain fatal"
        );
    }

    #[test]
    fn callback_completion_retains_timeout_and_late_provider_without_reclassification() {
        use std::error::Error;

        let primary = EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::Agent,
            timeout: Duration::from_secs(3),
        };
        let completion = EvalExecutionError::ClassifiedTrial(ClassifiedTrialFailure::new(
            CauseCode::ProviderFailure,
            "redacted late provider failure",
        ));
        let error = EvalExecutionError::CallbackCompletion {
            primary: Box::new(primary.clone()),
            completion: Box::new(completion.clone()),
        };
        assert_eq!(
            error.classified_trial_cause(),
            primary.classified_trial_cause()
        );
        assert_eq!(
            error.source().map(ToString::to_string),
            Some(primary.to_string())
        );
        let EvalExecutionError::CallbackCompletion {
            primary: retained,
            completion: late,
        } = &error
        else {
            panic!("both callback outcomes must remain typed");
        };
        assert_eq!(retained.as_ref(), &primary);
        assert_eq!(late.as_ref(), &completion);
        assert!(!error.has_fatal_invariant());
        assert!(error.to_string().contains("retained completion failed"));
    }

    #[test]
    fn required_report_failure_is_fatal_without_becoming_retirement_uncertainty() {
        use std::error::Error;

        for phase in [EvalExecutionPhase::Agent, EvalExecutionPhase::Verifier] {
            let primary = EvalExecutionError::Timeout {
                phase,
                timeout: Duration::from_secs(3),
            };
            let late =
                EvalExecutionError::NativeGraphModel("required canonical append failed".into());
            let report = EvalExecutionError::RequiredReportFailure {
                source: Box::new(late.clone()),
            };
            assert_eq!(
                report.source().map(ToString::to_string),
                Some(late.to_string())
            );
            assert!(report.has_fatal_invariant());
            let fatal = EvalExecutionError::CallbackCompletion {
                primary: Box::new(primary.clone()),
                completion: Box::new(report),
            };
            assert!(fatal.has_fatal_invariant());
            assert_eq!(fatal.classified_trial_cause(), None);
            assert_eq!(
                fatal.source().map(ToString::to_string),
                Some(primary.to_string())
            );
            assert!(
                fatal
                    .to_string()
                    .contains("required canonical append failed")
            );
            let ordinary = EvalExecutionError::CallbackCompletion {
                primary: Box::new(primary.clone()),
                completion: Box::new(late),
            };
            assert!(!ordinary.has_fatal_invariant());
            assert_eq!(
                ordinary.classified_trial_cause(),
                primary.classified_trial_cause()
            );
        }
    }

    #[test]
    fn callback_completion_cannot_hide_either_fatal_invariant() {
        let provider = || {
            EvalExecutionError::ClassifiedTrial(ClassifiedTrialFailure::new(
                CauseCode::ProviderFailure,
                "redacted provider failure",
            ))
        };
        for (primary, completion) in [
            (
                provider(),
                EvalExecutionError::InvalidWorkspace("late identity mismatch".into()),
            ),
            (
                EvalExecutionError::InvalidRecipe("original preflight"),
                provider(),
            ),
        ] {
            let error = EvalExecutionError::CallbackCompletion {
                primary: Box::new(primary),
                completion: Box::new(completion),
            };
            assert!(error.has_fatal_invariant());
            assert_eq!(error.classified_trial_cause(), None);
            let wrapped = EvalExecutionError::CleanupFailure {
                primary: Box::new(provider()),
                cleanup: Box::new(error),
            };
            assert_eq!(wrapped.classified_trial_cause(), None);
        }
    }

    /// Docker and Compose phase labels decide outcomes, not only messages:
    /// a teardown or owned-resource discovery timeout labelled `Cleanup` is
    /// fatal, while the same timeout under `CollectionHook` stays an
    /// ordinary cleanup failure, and a verifier test-install timeout labelled
    /// `Verifier` scores as a verifier failure.
    #[test]
    fn docker_timeout_phase_labels_decide_trial_outcomes() {
        let timeout = |phase| EvalExecutionError::Timeout {
            phase,
            timeout: Duration::from_secs(3),
        };
        let after_provider_failure = |cleanup| EvalExecutionError::CleanupFailure {
            primary: Box::new(EvalExecutionError::ClassifiedTrial(
                ClassifiedTrialFailure::new(
                    CauseCode::ProviderFailure,
                    "redacted provider failure",
                ),
            )),
            cleanup: Box::new(cleanup),
        };
        assert!(timeout(EvalExecutionPhase::Cleanup).has_fatal_invariant());
        assert_eq!(
            after_provider_failure(timeout(EvalExecutionPhase::Cleanup)).classified_trial_cause(),
            None,
            "a cleanup timeout cannot become a classified attempt"
        );
        assert_eq!(
            after_provider_failure(timeout(EvalExecutionPhase::CollectionHook))
                .classified_trial_cause(),
            Some(CauseCode::UnclassifiedFailure)
        );
        assert_eq!(
            timeout(EvalExecutionPhase::Verifier).classified_trial_cause(),
            Some(CauseCode::VerifierFailed)
        );
    }

    #[test]
    fn fatal_cleanup_invariant_cannot_become_a_classified_attempt() {
        let provider = || {
            EvalExecutionError::ClassifiedTrial(ClassifiedTrialFailure::new(
                CauseCode::ProviderFailure,
                "redacted provider failure",
            ))
        };
        let ordinary_cleanup = EvalExecutionError::CleanupFailure {
            primary: Box::new(provider()),
            cleanup: Box::new(EvalExecutionError::ProcessFailure(
                "cleanup failed".to_owned(),
            )),
        };
        assert_eq!(
            ordinary_cleanup.classified_trial_cause(),
            Some(CauseCode::UnclassifiedFailure)
        );
        let nested_fatal_cleanup = EvalExecutionError::CleanupFailure {
            primary: Box::new(provider()),
            cleanup: Box::new(EvalExecutionError::CleanupFailure {
                primary: Box::new(EvalExecutionError::ProcessFailure(
                    "cleanup failed".to_owned(),
                )),
                cleanup: Box::new(EvalExecutionError::InvalidWorkspace(
                    "identity mismatch".to_owned(),
                )),
            }),
        };
        assert_eq!(
            nested_fatal_cleanup.classified_trial_cause(),
            None,
            "nested cleanup identity violations remain fatal"
        );
    }
}
