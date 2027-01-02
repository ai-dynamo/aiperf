// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Trial cleanup composition, healthchecks, and failure classification.

use super::*;
use crate::model::wire::plan::{ComposeServiceName, EnvironmentPlan, HealthcheckPlan};

pub(super) fn finish_with_cleanup<T>(
    clock: Rc<dyn Clock>,
    runtime: &dyn DockerRuntime,
    containers: Vec<String>,
    image: &str,
    outcome: Result<T, EvalExecutionError>,
) -> Result<T, EvalExecutionError> {
    let cleanup = remove_containers_and_owned_image(clock, runtime, containers, image);
    combine_primary_and_cleanup(outcome, cleanup, "Docker evaluation resources")
}

pub(super) fn remove_containers_and_owned_image(
    clock: Rc<dyn Clock>,
    runtime: &dyn DockerRuntime,
    containers: Vec<String>,
    image: &str,
) -> Result<(), EvalExecutionError> {
    let deadline = Deadline::from_phase_timeout(
        clock,
        EvalExecutionPhase::Cleanup,
        crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE,
    );
    if let Some(error) = remove_containers_with_shared_deadline(&deadline, runtime, containers) {
        return Err(error);
    }
    runtime
        .remove(
            &DockerRemoveRequest::owned_image_tag(image, image)
                .with_deadline(deadline.remaining()?),
        )
        .map_err(unconfirmed_post_trial_cleanup)
}

fn unconfirmed_post_trial_cleanup(error: EvalExecutionError) -> EvalExecutionError {
    match error {
        EvalExecutionError::PostTrialCleanupUncertain { .. } => error,
        source => EvalExecutionError::PostTrialCleanupUncertain {
            source: Box::new(source),
        },
    }
}

pub(super) fn redact_classified_docker_diagnostic(error: EvalExecutionError) -> EvalExecutionError {
    match error {
        EvalExecutionError::ClassifiedTrial(failure) => EvalExecutionError::ClassifiedTrial(
            ClassifiedTrialFailure::new(failure.cause(), "Docker trial failed"),
        ),
        EvalExecutionError::CleanupFailure { primary, cleanup } => {
            EvalExecutionError::CleanupFailure {
                primary: Box::new(redact_classified_docker_diagnostic(*primary)),
                cleanup: Box::new(redact_classified_docker_diagnostic(*cleanup)),
            }
        }
        EvalExecutionError::CallbackCompletion {
            primary,
            completion,
        } => EvalExecutionError::CallbackCompletion {
            primary: Box::new(redact_classified_docker_diagnostic(*primary)),
            completion: Box::new(redact_classified_docker_diagnostic(*completion)),
        },
        EvalExecutionError::RequiredReportFailure { source } => {
            EvalExecutionError::RequiredReportFailure {
                source: Box::new(redact_classified_docker_diagnostic(*source)),
            }
        }
        EvalExecutionError::PostTrialCleanupUncertain { source } => {
            EvalExecutionError::PostTrialCleanupUncertain {
                source: Box::new(redact_classified_docker_diagnostic(*source)),
            }
        }
        EvalExecutionError::VerifierProcessFailure { stage } => {
            EvalExecutionError::VerifierProcessFailure { stage }
        }
        EvalExecutionError::VerifierFailed { exit_status, .. } => {
            EvalExecutionError::VerifierFailed {
                exit_status,
                reason: "Docker verifier evidence is invalid".to_owned(),
            }
        }
        EvalExecutionError::ContainerTeardown { .. } => EvalExecutionError::ContainerTeardown {
            container: "Docker resource".to_owned(),
            reason: "cleanup could not be confirmed".to_owned(),
        },
        EvalExecutionError::TerminalUncertainty { phase, .. } => {
            EvalExecutionError::TerminalUncertainty {
                phase,
                container: "Docker resource".to_owned(),
                reason: "terminal state could not be confirmed".to_owned(),
            }
        }
        EvalExecutionError::Timeout { phase, timeout } => {
            EvalExecutionError::Timeout { phase, timeout }
        }
        EvalExecutionError::InvalidRecipe(field) => EvalExecutionError::InvalidRecipe(field),
        EvalExecutionError::InvalidWorkspace(_) => {
            EvalExecutionError::InvalidWorkspace("Docker workspace identity is invalid".to_owned())
        }
        EvalExecutionError::MissingCapability(capability) => {
            EvalExecutionError::MissingCapability(capability)
        }
        EvalExecutionError::UnsupportedEnforcement(requirement) => {
            EvalExecutionError::UnsupportedEnforcement(requirement)
        }
        EvalExecutionError::InvalidCommand => EvalExecutionError::InvalidCommand,
        EvalExecutionError::MissingSecret(_) => {
            EvalExecutionError::MissingSecret("Docker secret reference".to_owned())
        }
        EvalExecutionError::Materialization(_) => {
            EvalExecutionError::Materialization("Docker source identity is invalid".to_owned())
        }
        EvalExecutionError::RuntimeContext(operation) => {
            EvalExecutionError::RuntimeContext(operation)
        }
        EvalExecutionError::UnsupportedMultiStep => EvalExecutionError::UnsupportedMultiStep,
        EvalExecutionError::Unhealthy(_) => {
            EvalExecutionError::Unhealthy("Docker service is unhealthy".to_owned())
        }
        EvalExecutionError::ArtifactNotFound(_) => {
            EvalExecutionError::ArtifactNotFound("Docker resource".to_owned())
        }
        EvalExecutionError::ArtifactCollection(_) => {
            EvalExecutionError::ArtifactCollection("Docker artifact collection failed".to_owned())
        }
        EvalExecutionError::BoundedOutputTooLarge => EvalExecutionError::BoundedOutputTooLarge,
        EvalExecutionError::CollectionHook { .. } => EvalExecutionError::CollectionHook {
            service: "Docker service".to_owned(),
            reason: "collection hook failed".to_owned(),
        },
        EvalExecutionError::ProcessSpawn(_) => {
            EvalExecutionError::ProcessSpawn("Docker command".to_owned())
        }
        EvalExecutionError::ProcessFailure(_) => {
            EvalExecutionError::ProcessFailure("Docker cleanup failed".to_owned())
        }
        EvalExecutionError::RegistryRateLimited {
            retry_after_seconds,
        } => EvalExecutionError::RegistryRateLimited {
            retry_after_seconds,
        },
        // Cancellation carries no diagnostic content; it passes through like
        // the typed registry classification.
        EvalExecutionError::Cancelled => EvalExecutionError::Cancelled,
        EvalExecutionError::NativeGraphModel(_) => {
            EvalExecutionError::NativeGraphModel("Docker native graph failed".to_owned())
        }
    }
}

pub(super) fn fatal_docker_cleanup_error(
    error: &EvalExecutionError,
) -> Option<&EvalExecutionError> {
    match error {
        EvalExecutionError::InvalidRecipe(_)
        | EvalExecutionError::InvalidWorkspace(_)
        | EvalExecutionError::MissingCapability(_)
        | EvalExecutionError::UnsupportedEnforcement(_)
        | EvalExecutionError::InvalidCommand
        | EvalExecutionError::MissingSecret(_)
        | EvalExecutionError::Materialization(_)
        | EvalExecutionError::RuntimeContext(_)
        | EvalExecutionError::UnsupportedMultiStep
        | EvalExecutionError::RequiredReportFailure { .. }
        | EvalExecutionError::PostTrialCleanupUncertain { .. }
        | EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::Cleanup,
            ..
        } => Some(error),
        EvalExecutionError::CleanupFailure { primary, cleanup } => {
            fatal_docker_cleanup_error(primary).or_else(|| fatal_docker_cleanup_error(cleanup))
        }
        EvalExecutionError::CallbackCompletion {
            primary,
            completion,
        } => fatal_docker_cleanup_error(primary).or_else(|| fatal_docker_cleanup_error(completion)),
        _ => None,
    }
}

pub(super) fn combine_primary_and_cleanup<T>(
    outcome: Result<T, EvalExecutionError>,
    cleanup: Result<(), EvalExecutionError>,
    _container: impl Into<String>,
) -> Result<T, EvalExecutionError> {
    let cleanup = cleanup.map_err(unconfirmed_post_trial_cleanup);
    match (outcome, cleanup) {
        (Err(primary), Err(cleanup)) => {
            // Keep both typed failures, but never format untrusted provider diagnostics from
            // either branch of a classified (possibly nested) cleanup failure.
            let (primary, cleanup) = if primary.classified_trial_cause().is_some() {
                (
                    redact_classified_docker_diagnostic(primary),
                    redact_classified_docker_diagnostic(cleanup),
                )
            } else {
                (primary, cleanup)
            };
            if let Some(fatal) = fatal_docker_cleanup_error(&cleanup) {
                // Hoist fatal cleanup identity or terminal uncertainty so a classified
                // trial cannot turn unconfirmed cleanup into a result; retain both errors.
                return Err(EvalExecutionError::CleanupFailure {
                    primary: Box::new((*fatal).clone()),
                    cleanup: Box::new(EvalExecutionError::CleanupFailure {
                        primary: Box::new(primary),
                        cleanup: Box::new(cleanup),
                    }),
                });
            }
            Err(EvalExecutionError::CleanupFailure {
                primary: Box::new(primary),
                cleanup: Box::new(cleanup),
            })
        }
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(error)) => Err(error),
        (Ok(result), Ok(())) => Ok(result),
    }
}

pub(super) fn remove_containers_with_deadline(
    clock: Rc<dyn Clock>,
    runtime: &dyn DockerRuntime,
    containers: Vec<String>,
) -> Option<EvalExecutionError> {
    let deadline = Deadline::from_phase_timeout(
        clock,
        EvalExecutionPhase::Cleanup,
        crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE,
    );
    remove_containers_with_shared_deadline(&deadline, runtime, containers)
}

fn remove_containers_with_shared_deadline(
    deadline: &Deadline,
    runtime: &dyn DockerRuntime,
    containers: Vec<String>,
) -> Option<EvalExecutionError> {
    containers
        .into_iter()
        .rev()
        .fold(None, |first_error, container| {
            let removal = deadline.remaining().and_then(|remaining| {
                runtime.remove(
                    &DockerRemoveRequest::new(["rm", "--force", "--volumes", &container])
                        .with_deadline(remaining),
                )
            });
            first_error.or(removal.err().map(unconfirmed_post_trial_cleanup))
        })
}

pub(super) static NEXT_DOCKER_RUN_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn is_healthcheck_terminal_failure(error: &EvalExecutionError) -> bool {
    matches!(
        error,
        EvalExecutionError::ClassifiedTrial(_)
            | EvalExecutionError::Timeout { .. }
            | EvalExecutionError::CleanupFailure { .. }
            | EvalExecutionError::ContainerTeardown { .. }
            | EvalExecutionError::TerminalUncertainty { .. }
            | EvalExecutionError::InvalidRecipe(_)
            | EvalExecutionError::InvalidWorkspace(_)
            | EvalExecutionError::MissingCapability(_)
            | EvalExecutionError::UnsupportedEnforcement(_)
    )
}

// All parameters are required; a builder struct would add more complexity than it removes.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_healthcheck(
    clock: Rc<dyn Clock>,
    runtime: &dyn DockerRuntime,
    container: &str,
    environment: &EnvironmentPlan,
    workdir: Option<&str>,
    healthcheck: &HealthcheckPlan,
    network_lease: &str,
    secrets: &dyn SecretProvider,
) -> Result<(), EvalExecutionError> {
    run_healthcheck_with_deadline(
        clock,
        runtime,
        container,
        environment,
        workdir,
        healthcheck,
        network_lease,
        secrets,
        None,
    )
}

/// Run the original readiness schedule under its inherited phase deadline.
// All parameters are required; a builder struct would add more complexity than it removes.
#[allow(clippy::too_many_arguments)]
pub fn run_healthcheck_with_deadline(
    clock: Rc<dyn Clock>,
    runtime: &dyn DockerRuntime,
    container: &str,
    environment: &EnvironmentPlan,
    workdir: Option<&str>,
    healthcheck: &HealthcheckPlan,
    network_lease: &str,
    secrets: &dyn SecretProvider,
    deadline: Option<&Deadline>,
) -> Result<(), EvalExecutionError> {
    let mut schedule = crate::execution::contracts::execution::HealthcheckSchedule::new(
        healthcheck,
        clock.now_ns(),
    );
    let health_environment = resolve_environment(environment, secrets)?;
    loop {
        let probe_started_ns = clock.now_ns();
        let request = DockerExecRequest::new(
            container,
            healthcheck.command().iter().cloned(),
            health_environment.public().clone(),
            health_environment.secrets().clone(),
        )
        .with_phase(
            EvalExecutionPhase::Healthcheck,
            environment.user(),
            workdir,
            network_lease,
            Some(match deadline.map(Deadline::remaining).transpose()? {
                Some(remaining) => schedule.timeout().min(remaining),
                None => schedule.timeout(),
            }),
        );
        let error = match runtime.exec(&request) {
            Ok(()) => return Ok(()),
            Err(error) if is_healthcheck_terminal_failure(&error) => return Err(error),
            Err(error) => error,
        };
        let Some(interval) = schedule.after_failure(probe_started_ns) else {
            return Err(EvalExecutionError::Unhealthy(error.to_string()));
        };
        sleep_healthcheck_with_deadline(clock.clone(), interval, container, deadline)?;
    }
}

/// Wait out one readiness retry interval, clamped to the inherited phase deadline.
fn sleep_healthcheck_with_deadline(
    clock: Rc<dyn Clock>,
    duration: Duration,
    container: &str,
    deadline: Option<&Deadline>,
) -> Result<(), EvalExecutionError> {
    let duration = match deadline.map(Deadline::remaining).transpose()? {
        Some(remaining) => duration.min(remaining),
        None => duration,
    };
    sleep_with_clock(clock, duration, container)?;
    if let Some(deadline) = deadline {
        deadline.remaining()?;
    }
    Ok(())
}

fn sleep_with_clock(
    clock: Rc<dyn Clock>,
    duration: Duration,
    container: &str,
) -> Result<(), EvalExecutionError> {
    if !clock.is_virtual() {
        // Evaluation is a synchronous provider boundary. A real-clock delay
        // therefore blocks the calling thread instead of nesting Tokio's
        // `block_on` when the caller happens to be a Tokio task.
        std::thread::sleep(duration);
        return Ok(());
    }
    let completed = Rc::new(std::cell::Cell::new(false));
    let completion = completed.clone();
    let delay_ns = duration.as_nanos().min(i64::MAX as u128) as i64;
    let outcome = clock.clone().drive(Box::pin(async move {
        clock.sleep(delay_ns).await;
        completion.set(true);
    }));
    if outcome.deadlocked || !completed.get() {
        return Err(EvalExecutionError::TerminalUncertainty {
            phase: EvalExecutionPhase::Healthcheck,
            container: container.to_owned(),
            reason: "execution clock reached quiescence during healthcheck scheduling".to_owned(),
        });
    }
    Ok(())
}

pub(super) fn run_lease_healthcheck(
    clock: Rc<dyn Clock>,
    lease: &mut dyn TaskEnvironmentLease,
    environment: &EnvironmentPlan,
    healthcheck: &HealthcheckPlan,
    deadline: &Deadline,
    secrets: &dyn SecretProvider,
) -> Result<(), EvalExecutionError> {
    let main = lease.main_service().clone();
    let mut schedule = crate::execution::contracts::execution::HealthcheckSchedule::new(
        healthcheck,
        clock.now_ns(),
    );
    let health_environment = resolve_environment(environment, secrets)?;
    loop {
        let probe_started_ns = clock.now_ns();
        let error = match lease.exec(ServiceExecRequest {
            service: &main,
            arguments: healthcheck.command(),
            public_environment: health_environment.public().clone(),
            secret_environment: health_environment.secrets().clone(),
            phase: EvalExecutionPhase::Healthcheck,
            user: environment.user(),
            workdir: environment.workdir(),
            deadline: Some(schedule.timeout().min(deadline.remaining()?)),
        }) {
            Ok(()) => {
                deadline.remaining()?;
                return Ok(());
            }
            Err(error) if is_healthcheck_terminal_failure(&error) => return Err(error),
            Err(error) => error,
        };
        deadline.remaining()?;
        let Some(interval) = schedule.after_failure(probe_started_ns) else {
            return Err(EvalExecutionError::Unhealthy(error.to_string()));
        };
        sleep_healthcheck_with_deadline(clock.clone(), interval, main.as_str(), Some(deadline))?;
    }
}

pub(super) fn prepare_lease_workdir_for_user(
    lease: &mut dyn TaskEnvironmentLease,
    service: &ComposeServiceName,
    user: Option<&str>,
    execution_phase: EvalExecutionPhase,
    workdir: Option<&str>,
    deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    let Some(workdir) = workdir else {
        return Ok(());
    };
    let Some(user) = user else {
        return Ok(());
    };
    if user == "root" {
        return Ok(());
    }
    lease.exec(ServiceExecRequest {
        service,
        arguments: &prepare_workdir_arguments(workdir, user),
        public_environment: Default::default(),
        secret_environment: Default::default(),
        phase: execution_phase,
        user: Some("root"),
        workdir: Some("/"),
        deadline,
    })
}

pub(super) fn prepare_workdir_arguments(workdir: &str, user: &str) -> Vec<String> {
    vec![
        "/bin/sh".to_owned(),
        "-ec".to_owned(),
        "mkdir -p -- \"$1\"\nchown -- \"$2\" \"$1\"\nexec su -s /bin/sh -c 'test -w \"$0\"' -- \"$2\" \"$1\""
            .to_owned(),
        "--".to_owned(),
        workdir.to_owned(),
        user.to_owned(),
    ]
}

/// Resolve host-owned environment secrets at the existing execution boundary.
pub struct HostSecretProvider;

impl SecretProvider for HostSecretProvider {
    fn resolve(
        &self,
        name: &super::super::EnvName,
    ) -> Result<super::super::SecretValue, EvalExecutionError> {
        std::env::var(name)
            .map(super::super::SecretValue::new)
            .map_err(|_| EvalExecutionError::MissingSecret(name.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn required_report_redaction_retains_fatal_wrapper_and_nested_causes() {
        let redacted =
            redact_classified_docker_diagnostic(EvalExecutionError::RequiredReportFailure {
                source: Box::new(EvalExecutionError::CallbackCompletion {
                    primary: Box::new(EvalExecutionError::NativeGraphModel(
                        "private report primary".to_owned(),
                    )),
                    completion: Box::new(EvalExecutionError::ProcessFailure(
                        "private report completion".to_owned(),
                    )),
                }),
            });
        assert!(!redacted.to_string().contains("private"));
        assert!(!format!("{redacted:?}").contains("private"));
        let EvalExecutionError::RequiredReportFailure { source } = &redacted else {
            panic!("report failure must not become retirement uncertainty");
        };
        assert!(
            matches!(source.as_ref(), EvalExecutionError::CallbackCompletion { primary, completion }
                if matches!(primary.as_ref(), EvalExecutionError::NativeGraphModel(_))
                    && matches!(completion.as_ref(), EvalExecutionError::ProcessFailure(_))
            )
        );
        assert_eq!(redacted.classified_trial_cause(), None);
        assert!(std::ptr::eq(
            fatal_docker_cleanup_error(&redacted).unwrap(),
            &redacted
        ));
    }

    #[test]
    fn required_report_completion_preserves_original_timeout_and_provider_failures() {
        for original in [
            EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Agent,
                timeout: Duration::from_secs(3),
            },
            EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Verifier,
                timeout: Duration::from_secs(5),
            },
            EvalExecutionError::ClassifiedTrial(ClassifiedTrialFailure::new(
                CauseCode::ProviderFailure,
                "private provider failure",
            )),
        ] {
            let expected = redact_classified_docker_diagnostic(original.clone());
            let report = EvalExecutionError::RequiredReportFailure {
                source: Box::new(EvalExecutionError::NativeGraphModel(
                    "private required append".to_owned(),
                )),
            };
            let redacted =
                redact_classified_docker_diagnostic(EvalExecutionError::CallbackCompletion {
                    primary: Box::new(original),
                    completion: Box::new(report),
                });
            assert!(!redacted.to_string().contains("private"));
            let EvalExecutionError::CallbackCompletion {
                primary,
                completion,
            } = &redacted
            else {
                panic!("preserve the independent original callback failure");
            };
            assert_eq!(primary.as_ref(), &expected);
            assert!(matches!(
                completion.as_ref(),
                EvalExecutionError::RequiredReportFailure { .. }
            ));
            assert_eq!(redacted.classified_trial_cause(), None);
            assert!(std::ptr::eq(
                fatal_docker_cleanup_error(&redacted).unwrap(),
                completion.as_ref(),
            ));
        }
    }

    #[test]
    fn callback_completion_redaction_preserves_nested_timeouts_and_late_causes() {
        const PRIVATE: &str = "private-callback-diagnostic-canary";
        for late_fatal in [false, true] {
            let late = if late_fatal {
                EvalExecutionError::InvalidWorkspace(PRIVATE.to_owned())
            } else {
                EvalExecutionError::ClassifiedTrial(ClassifiedTrialFailure::new(
                    CauseCode::ProviderFailure,
                    PRIVATE,
                ))
            };
            let error = EvalExecutionError::CallbackCompletion {
                primary: Box::new(EvalExecutionError::Timeout {
                    phase: EvalExecutionPhase::Agent,
                    timeout: Duration::from_secs(3),
                }),
                completion: Box::new(EvalExecutionError::CleanupFailure {
                    primary: Box::new(EvalExecutionError::CallbackCompletion {
                        primary: Box::new(EvalExecutionError::Timeout {
                            phase: EvalExecutionPhase::Verifier,
                            timeout: Duration::from_secs(5),
                        }),
                        completion: Box::new(late),
                    }),
                    cleanup: Box::new(EvalExecutionError::ProcessFailure(PRIVATE.to_owned())),
                }),
            };
            let redacted = redact_classified_docker_diagnostic(error);
            assert!(!redacted.to_string().contains(PRIVATE));
            assert!(!format!("{redacted:?}").contains(PRIVATE));
            let EvalExecutionError::CallbackCompletion {
                primary,
                completion,
            } = &redacted
            else {
                panic!("retain both callback causes, not a cleanup projection");
            };
            assert_eq!(
                primary.as_ref(),
                &EvalExecutionError::Timeout {
                    phase: EvalExecutionPhase::Agent,
                    timeout: Duration::from_secs(3),
                }
            );
            let EvalExecutionError::CleanupFailure { primary, cleanup } = completion.as_ref()
            else {
                panic!("retain nested cleanup structure");
            };
            assert!(matches!(
                cleanup.as_ref(),
                EvalExecutionError::ProcessFailure(_)
            ));
            let EvalExecutionError::CallbackCompletion {
                primary,
                completion,
            } = primary.as_ref()
            else {
                panic!("retain nested callback structure");
            };
            assert_eq!(
                primary.as_ref(),
                &EvalExecutionError::Timeout {
                    phase: EvalExecutionPhase::Verifier,
                    timeout: Duration::from_secs(5),
                }
            );
            if late_fatal {
                assert!(matches!(
                    completion.as_ref(),
                    EvalExecutionError::InvalidWorkspace(_)
                ));
                assert!(std::ptr::eq(
                    fatal_docker_cleanup_error(&redacted).unwrap(),
                    completion.as_ref(),
                ));
            } else {
                assert_eq!(
                    completion.classified_trial_cause(),
                    Some(CauseCode::ProviderFailure)
                );
                assert!(fatal_docker_cleanup_error(&redacted).is_none());
            }
        }
    }

    #[test]
    fn callback_completion_redacts_both_independent_diagnostics() {
        let redacted =
            redact_classified_docker_diagnostic(EvalExecutionError::CallbackCompletion {
                primary: Box::new(EvalExecutionError::NativeGraphModel(
                    "private primary".to_owned(),
                )),
                completion: Box::new(EvalExecutionError::ProcessFailure(
                    "private completion".to_owned(),
                )),
            });
        assert!(!redacted.to_string().contains("private"));
        assert!(!format!("{redacted:?}").contains("private"));
        assert!(matches!(redacted,
            EvalExecutionError::CallbackCompletion { primary, completion }
                if matches!(primary.as_ref(), EvalExecutionError::NativeGraphModel(_))
                    && matches!(completion.as_ref(), EvalExecutionError::ProcessFailure(_))
        ));
    }

    #[test]
    fn callback_completion_fatal_search_checks_both_original_causes() {
        for fatal in [
            EvalExecutionError::InvalidWorkspace("private workspace identity".to_owned()),
            EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Cleanup,
                timeout: Duration::from_secs(7),
            },
        ] {
            for primary_is_fatal in [false, true] {
                let other = EvalExecutionError::ProcessFailure("late provider failure".to_owned());
                let (primary, completion) = if primary_is_fatal {
                    (fatal.clone(), other)
                } else {
                    (other, fatal.clone())
                };
                let callback = EvalExecutionError::CallbackCompletion {
                    primary: Box::new(primary),
                    completion: Box::new(completion),
                };
                let error = EvalExecutionError::CleanupFailure {
                    primary: Box::new(EvalExecutionError::Cancelled),
                    cleanup: Box::new(callback),
                };
                let EvalExecutionError::CleanupFailure { cleanup, .. } = &error else {
                    panic!("unexpected test case");
                };
                let EvalExecutionError::CallbackCompletion {
                    primary,
                    completion,
                } = cleanup.as_ref()
                else {
                    panic!("unexpected test case");
                };
                let expected = if primary_is_fatal {
                    primary
                } else {
                    completion
                };
                let found = fatal_docker_cleanup_error(&error).unwrap();
                assert_eq!(found, &fatal);
                assert!(std::ptr::eq(found, expected.as_ref()));
                assert_eq!(error.classified_trial_cause(), None);
            }
        }
    }

    #[test]
    fn healthcheck_retry_waits_its_full_interval_without_a_phase_deadline() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());

        let result = sleep_healthcheck_with_deadline(
            clock.clone(),
            Duration::from_secs(5),
            "task-container",
            None,
        );

        assert_eq!(result, Ok(()));
        assert_eq!(clock.now_ns(), 5_000_000_000);
    }

    #[test]
    fn healthcheck_retry_wait_is_clamped_to_the_phase_deadline_and_then_times_out() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let deadline = Deadline::from_phase_timeout(
            clock.clone(),
            EvalExecutionPhase::Healthcheck,
            Duration::from_secs(3),
        );

        let result = sleep_healthcheck_with_deadline(
            clock.clone(),
            Duration::from_secs(5),
            "task-container",
            Some(&deadline),
        );

        assert_eq!(
            result,
            Err(EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Healthcheck,
                timeout: Duration::from_secs(3),
            })
        );
        assert_eq!(clock.now_ns(), 3_000_000_000);
    }
}
