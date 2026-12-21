// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn docker_build_failure_classifies_only_a_failed_build_command() {
    let failure = super::classify_docker_build_failure(EvalExecutionError::ProcessFailure(
        "untrusted Docker stderr: token=private-canary-value".to_owned(),
    ));
    assert_eq!(
        failure.classified_trial_cause(),
        Some(crate::model::report::vocabulary::CauseCode::EnvironmentBuildFailed)
    );
    // The public surfaces stay content-free: the fixed reason only.
    assert_eq!(
        failure.to_string(),
        "trial failed: Docker task environment build failed"
    );
    assert!(!failure.to_string().contains("private-canary-value"));
    assert!(!format!("{failure:?}").contains("private-canary-value"));
    // The task-private channel keeps the bounded redacted diagnostic: the
    // credential value is redacted, the surrounding evidence survives.
    let EvalExecutionError::ClassifiedTrial(classified) = &failure else {
        panic!("a failed build command classifies as a typed trial failure");
    };
    let diagnostic = classified
        .task_private_diagnostic()
        .expect("the build's bounded redacted diagnostic is retained");
    assert!(diagnostic.contains("untrusted Docker stderr:"));
    assert!(diagnostic.contains("token="));
    assert!(!diagnostic.contains("private-canary-value"));
    for fatal in [
        EvalExecutionError::ProcessSpawn("docker unavailable".to_owned()),
        EvalExecutionError::InvalidRecipe("source identity"),
        EvalExecutionError::UnsupportedEnforcement("build network"),
    ] {
        assert_eq!(super::classify_docker_build_failure(fatal.clone()), fatal);
    }
}

#[test]
fn docker_build_failure_diagnostic_is_tail_bounded_and_never_empty() {
    // A blank diagnostic persists nothing, so no content-free artifact exists.
    let blank = super::classify_docker_build_failure(EvalExecutionError::ProcessFailure(
        "  \n\t ".to_owned(),
    ));
    let EvalExecutionError::ClassifiedTrial(classified) = &blank else {
        panic!("a failed build command classifies as a typed trial failure");
    };
    assert_eq!(classified.task_private_diagnostic(), None);

    // An oversized diagnostic keeps its tail — the builder's failure summary
    // ends the stream — under the marker, within the capture's own 4 KiB bound.
    let head = "LEADING-EVIDENCE-MARKER";
    let tail = "TRAILING-EVIDENCE-MARKER";
    let oversized = format!("{head}\n{}\n{tail}", "x".repeat(8192));
    let failure =
        super::classify_docker_build_failure(EvalExecutionError::ProcessFailure(oversized));
    let EvalExecutionError::ClassifiedTrial(classified) = &failure else {
        panic!("a failed build command classifies as a typed trial failure");
    };
    let diagnostic = classified
        .task_private_diagnostic()
        .expect("the bounded diagnostic is retained");
    assert!(diagnostic.len() <= 4096);
    assert!(diagnostic.starts_with("<truncated>\n"));
    assert!(diagnostic.ends_with(tail));
    assert!(!diagnostic.contains(head));
}

#[test]
fn docker_build_failure_diagnostic_cap_is_bytes_on_a_char_boundary() {
    // The cap is BYTES (matching the 4 KiB stream tail): 3-byte code points
    // straddling the cut move whole to the next char boundary (the cut at
    // byte 4940 of 9024 lands inside a '€'), so the retained diagnostic is
    // always valid UTF-8 within the byte cap.
    let tail = "TRAILING-EVIDENCE-MARKER";
    let oversized = format!("{}{tail}", "\u{20ac}".repeat(3000));
    let failure =
        super::classify_docker_build_failure(EvalExecutionError::ProcessFailure(oversized));
    let EvalExecutionError::ClassifiedTrial(classified) = &failure else {
        panic!("a failed build command classifies as a typed trial failure");
    };
    let diagnostic = classified
        .task_private_diagnostic()
        .expect("the bounded diagnostic is retained");
    assert!(diagnostic.len() <= 4096);
    assert!(diagnostic.starts_with("<truncated>\n"));
    assert!(diagnostic.ends_with(tail));
}

#[test]
fn healthcheck_does_not_erase_proven_container_loss_or_preflight_errors() {
    for error in [
        EvalExecutionError::ContainerTeardown {
            container: "lost".to_owned(),
            reason: "removal uncertain".to_owned(),
        },
        EvalExecutionError::TerminalUncertainty {
            phase: EvalExecutionPhase::Healthcheck,
            container: "lost".to_owned(),
            reason: "client still active".to_owned(),
        },
        EvalExecutionError::InvalidRecipe("sealed identity"),
    ] {
        assert!(super::is_healthcheck_terminal_failure(&error));
    }
    assert!(!super::is_healthcheck_terminal_failure(
        &EvalExecutionError::ProcessFailure("unhealthy task".to_owned())
    ));
}

#[test]
fn docker_execution_classifies_failed_build_before_creating_the_agent() {
    struct FailingBuild {
        removed: RefCell<Vec<Vec<String>>>,
    }

    impl DockerRuntime for FailingBuild {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
                .with_docker()
                .with_image_source()
                .with_resource_limits()
                .with_users()
                .with_phase_env()
                .with_workdir()
                .with_phase_timeouts()
                .with_healthchecks()
                .with_separate_verifier()
                .with_no_network()
                .with_public_network()
        }

        fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
            Ok(("linux".to_owned(), "amd64".to_owned()))
        }

        fn build_image_id(
            &self,
            request: &DockerBuildRequest,
        ) -> Result<String, EvalExecutionError> {
            self.build(request)?;
            panic!("failed build cannot produce an image ID")
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            Err(EvalExecutionError::ProcessFailure(
                "Dockerfile RUN false; credential=private-value".to_owned(),
            ))
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("a failed build cannot create the agent container")
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("a failed build cannot start the agent container")
        }

        fn exec(&self, _: &super::DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("a failed build cannot execute the agent")
        }

        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            panic!("a failed build cannot copy verifier files")
        }

        fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            self.removed
                .borrow_mut()
                .push(request.public_arguments().to_vec());
            Ok(())
        }
    }

    let (_task, imported) = imported_plan_with_network("no-network");
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:0000000000000000000000000000000000000000000000000000000000000000",
        None,
    )
    .expect("standard recipe");
    let runtime = FailingBuild {
        removed: RefCell::new(Vec::new()),
    };
    let failure = DockerProcessSandbox::with_clock(Rc::new(SimClock::new()))
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["/bin/true".to_owned()],
            &super::HostSecretProvider,
        )
        .expect_err("the failed image build cannot enter agent execution");
    assert_eq!(
        failure.classified_trial_cause(),
        Some(crate::model::report::vocabulary::CauseCode::EnvironmentBuildFailed)
    );
    assert!(!failure.to_string().contains("private-value"));
    assert!(!format!("{failure:?}").contains("private-value"));
    // The task-private channel retains the bounded provider evidence for the
    // trial-private artifact; public surfaces keep the fixed reason.
    let EvalExecutionError::ClassifiedTrial(classified) = &failure else {
        panic!("a failed build command classifies as a typed trial failure");
    };
    assert!(
        classified
            .task_private_diagnostic()
            .is_some_and(|diagnostic| diagnostic.contains("Dockerfile RUN false"))
    );
    assert_eq!(runtime.removed.borrow().len(), 2);
}

#[test]
fn quiet_build_output_requires_one_canonical_image_id() {
    let valid = format!("{BOUND_TEST_IMAGE_ID}\n");
    assert_eq!(
        super::parse_docker_quiet_build_id(valid.as_bytes()).expect("quiet build ID"),
        BOUND_TEST_IMAGE_ID
    );
    let invalid = [
        BOUND_TEST_IMAGE_ID.as_bytes().to_vec(),
        format!("{BOUND_TEST_IMAGE_ID}\nextra\n").into_bytes(),
        format!("{}\n", BOUND_TEST_IMAGE_ID.to_uppercase()).into_bytes(),
        b"secret=do-not-disclose\n".to_vec(),
        b"sha256:short\n".to_vec(),
        b"\xff\n".to_vec(),
    ];
    for bytes in invalid {
        let error = super::parse_docker_quiet_build_id(&bytes)
            .expect_err("malformed or extraneous Docker output must fail closed");
        assert!(matches!(
            error,
            EvalExecutionError::UnsupportedEnforcement("Docker image build identity")
        ));
        assert!(!error.to_string().contains("do-not-disclose"));
    }
}

#[test]
fn source_built_task_rejects_same_platform_swap_before_first_inspection() {
    let (_task, imported) = imported_plan_with_network("no-network");
    let recipe = HarborSandboxRecipe::for_standard_task(format!("sha256:{}", "0".repeat(64)), None)
        .expect("standard recipe");
    let runtime = ImageBindingRuntime {
        swap_before_create: Cell::new(1),
        ..Default::default()
    };
    let error = DockerProcessSandbox::with_clock(Rc::new(SimClock::new()))
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["/bin/true".to_owned()],
            &super::HostSecretProvider,
        )
        .expect_err("first mutable tag inspect cannot replace the build-produced image ID");
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("Docker image identity binding")
    ));
    let calls = runtime.calls.borrow();
    assert_eq!(
        calls.as_slice(),
        [
            "platform",
            "build",
            // The plain-Dockerfile build carries the Harbor default
            // environment build deadline when the task authors none.
            "build-deadline:600000000000",
            "inspect-tag:1",
            "remove:rm",
            "remove:image"
        ]
    );
}

#[test]
fn explicit_environment_build_budget_reaches_the_runtime_request() {
    let (task, imported) = imported_plan_with_network("no-network");
    let runtime = ImageBindingRuntime::default();
    super::build_bound_task_image_for(
        &runtime,
        &task.path().join("task/environment"),
        "aiperf-eval:timeout",
        "none",
        &imported.package.source_digest(),
        "linux",
        "amd64",
        Some(Duration::from_secs(300)),
    )
    .unwrap();
    assert!(
        runtime
            .calls
            .borrow()
            .iter()
            .any(|call| call == "build-deadline:300000000000")
    );
}

#[test]
fn source_built_task_refuses_tag_swap_and_started_image_mismatch_before_work() {
    let (_task, imported) = imported_plan_with_network("no-network");
    let recipe = HarborSandboxRecipe::for_standard_task(format!("sha256:{}", "0".repeat(64)), None)
        .expect("standard recipe");
    for (swap_before_create, wrong_started_image) in [(2, false), (0, true)] {
        let runtime = ImageBindingRuntime {
            swap_before_create: Cell::new(swap_before_create),
            wrong_started_image,
            ..Default::default()
        };
        let error = DockerProcessSandbox::with_clock(Rc::new(SimClock::new()))
            .execute_with_runtime(
                &runtime,
                &recipe,
                &imported.package,
                imported.package.execution_plan(),
                &["/bin/true".to_owned()],
                &super::HostSecretProvider,
            )
            .expect_err("identity mismatch must stop before task work");
        assert!(matches!(
            error,
            EvalExecutionError::UnsupportedEnforcement("Docker image identity binding")
        ));
        let calls = runtime.calls.borrow();
        // The build request carries the package's environment build deadline
        // (the Harbor 600 s default for this unauthored fixture).
        assert_eq!(
            &calls[..4],
            [
                "platform",
                "build",
                "build-deadline:600000000000",
                "inspect-tag:1"
            ]
        );
        assert_eq!(calls[4], "inspect-tag:2");
        if wrong_started_image {
            assert!(calls[5].starts_with("create:"));
            assert!(calls[6].starts_with("start:"));
            assert!(calls[7].starts_with("inspect-started:"));
        } else {
            assert!(!calls.iter().any(|call| call.starts_with("create:")));
        }
        assert_eq!(&calls[calls.len() - 2..], ["remove:rm", "remove:image"]);
    }
}

#[test]
fn separate_verifier_rechecks_tag_after_task_work_without_creating_from_it() {
    let (task, imported) = imported_plan_with_network("no-network");
    let plan = imported.package.execution_plan();
    let source_step = &plan.steps()[0];
    let step = BenchmarkStepPlan::new(
        source_step.name().to_owned(),
        source_step.instruction().to_owned(),
        source_step.verifier_test_root().to_owned(),
        source_step.agent().clone(),
        VerifierPlan {
            phase: source_step.verifier().phase().clone(),
            mode: VerifierMode::Separate,
            environment: source_step.verifier().environment().clone(),
            storage_mb: source_step.verifier().storage_mb(),
            definition: source_step.verifier().definition().cloned(),
        },
        Vec::new(),
    );
    let runtime = ImageBindingRuntime {
        swap_before_create: Cell::new(3),
        ..Default::default()
    };
    let tag = "aiperf-eval:owned";
    let binding = super::build_bound_task_image(
        &runtime,
        &task.path().join("task/environment"),
        tag,
        "none",
        &imported.package.source_digest(),
        None,
    )
    .expect("freeze explicit build and inspected local identity");
    let task_workspace = tempfile::tempdir().expect("task workspace");
    super::create_planned_container(
        &runtime,
        "task",
        super::bound_image_for_create(&runtime, &binding, None).expect("task tag unchanged"),
        super::ContainerWorkspace::at_workdir(task_workspace.path(), None).with_trial_label(tag),
        plan.environment(),
        "none",
        None,
        None,
    )
    .expect("task created from immutable ID");
    runtime
        .start(&DockerStartRequest::new("task"))
        .expect("task started");
    super::verify_bound_started(&runtime, &binding, "task", None)
        .expect("started task uses frozen ID");
    runtime
        .calls
        .borrow_mut()
        .push("task-work-and-collection".to_owned());

    let collection = tempfile::tempdir().expect("private collection");
    let recipe = HarborSandboxRecipe::for_standard_task(format!("sha256:{}", "0".repeat(64)), None)
        .expect("standard recipe");
    let mut containers = vec!["task".to_owned()];
    let source_root = task.path().join("task");
    let mut session = DockerStepSession {
        clock: Rc::new(SimClock::new()),
        runtime: &runtime,
        recipe: &recipe,
        source_root: &source_root,
        environment: plan.environment(),
        image: tag,
        binding: Some(&binding),
        agent_container: "task",
        secrets: &super::HostSecretProvider,
        containers: &mut containers,
        artifact_collection: Some(collection),
    };
    let error =
        super::run_docker_verifier(&mut session, &step, &[], super::VerifierOutputMode::Discard)
            .expect_err("mutated tag cannot create the separate verifier");
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("Docker image identity binding")
    ));
    let error = super::finish_with_cleanup::<()>(
        Rc::new(SimClock::new()),
        &runtime,
        containers,
        tag,
        Err(error),
    )
    .expect_err("cleanup does not erase the identity failure");
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("Docker image identity binding")
    ));
    let calls = runtime.calls.borrow();
    let gap = calls
        .iter()
        .position(|call| call == "task-work-and-collection")
        .expect("task work gap");
    assert!(calls[gap - 1].starts_with("inspect-started:task"));
    assert_eq!(calls[gap + 1], "inspect-tag:3");
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.starts_with("create:"))
            .count(),
        1
    );
    assert_eq!(
        &calls[calls.len() - 3..],
        ["remove:rm", "remove:rm", "remove:image"]
    );
}

#[test]
fn keyless_driver_provider_failure_does_not_expose_bound_url() {
    let url = "http://keyless-model.example/v1/private-canary";
    let create_failure = EvalExecutionError::ProcessFailure(format!(
        "docker create rejected --env OPENAI_BASE_URL={url}"
    ));
    let redacted = super::redact_classified_docker_diagnostic(create_failure);
    assert!(matches!(redacted, EvalExecutionError::ProcessFailure(_)));
    assert!(!redacted.to_string().contains(url));

    let cleanup_failure = EvalExecutionError::CleanupFailure {
        primary: Box::new(EvalExecutionError::ProcessFailure(format!(
            "Docker task creation echoed {url}"
        ))),
        cleanup: Box::new(EvalExecutionError::ContainerTeardown {
            container: "task".to_owned(),
            reason: format!("Docker cleanup echoed {url}"),
        }),
    };
    let redacted = super::redact_classified_docker_diagnostic(cleanup_failure);
    assert!(matches!(
        redacted,
        EvalExecutionError::CleanupFailure { .. }
    ));
    assert!(!redacted.to_string().contains(url));
}

#[test]
fn classified_build_and_cleanup_failure_retain_both_events_without_raw_diagnostics() {
    let runtime = ImageCleanupRuntime {
        calls: RefCell::new(Vec::new()),
        fail_container: true,
        partial_create: false,
        advance_clock_on_remove: None,
    };
    let primary = super::classify_docker_build_failure(EvalExecutionError::ProcessFailure(
        "build stderr contains private-value".to_owned(),
    ));
    let failure = super::finish_with_cleanup::<()>(
        Rc::new(SimClock::new()),
        &runtime,
        vec!["task".to_owned()],
        "aiperf-eval:trial",
        Err(primary),
    )
    .expect_err("cleanup failure cannot erase the build cause");
    assert_eq!(failure.classified_trial_cause(), None);
    let EvalExecutionError::CleanupFailure { primary, cleanup } = &failure else {
        panic!("expected both typed primary and cleanup failures");
    };
    assert!(matches!(
        primary.as_ref(),
        EvalExecutionError::PostTrialCleanupUncertain { .. }
    ));
    let EvalExecutionError::CleanupFailure {
        primary: trial,
        cleanup: removal,
    } = cleanup.as_ref()
    else {
        panic!("original classified trial and failed removal must remain inspectable");
    };
    assert_eq!(
        trial.classified_trial_cause(),
        Some(CauseCode::EnvironmentBuildFailed)
    );
    // The nested-cleanup redaction rebuilds the classified failure without its
    // task-private diagnostic: a combined failure never retains the content.
    let EvalExecutionError::ClassifiedTrial(classified) = trial.as_ref() else {
        panic!("the nested primary stays a typed trial failure");
    };
    assert_eq!(classified.task_private_diagnostic(), None);
    assert!(matches!(
        removal.as_ref(),
        EvalExecutionError::PostTrialCleanupUncertain { source }
            if matches!(source.as_ref(), EvalExecutionError::ContainerTeardown { .. })
    ));
    assert!(!failure.to_string().contains("private-value"));
    assert!(!failure.to_string().contains("container still exists"));
    assert!(!format!("{failure:?}").contains("private-value"));
    assert_eq!(runtime.calls.borrow().len(), 1);
}

#[test]
fn verifier_process_failure_survives_redacted_cleanup() {
    let failure = super::combine_primary_and_cleanup::<()>(
        Err(EvalExecutionError::VerifierProcessFailure {
            stage: "reward archive",
        }),
        Err(EvalExecutionError::ProcessFailure(
            "private cleanup diagnostics".to_owned(),
        )),
        "Docker resources",
    )
    .expect_err("cleanup cannot erase typed verifier evidence failure");
    assert_eq!(failure.classified_trial_cause(), None);
    let EvalExecutionError::CleanupFailure { primary, cleanup } = &failure else {
        panic!("retain primary and cleanup");
    };
    assert!(matches!(
        primary.as_ref(),
        EvalExecutionError::PostTrialCleanupUncertain { .. }
    ));
    assert!(matches!(
        cleanup.as_ref(),
        EvalExecutionError::CleanupFailure { primary, cleanup }
            if matches!(primary.as_ref(), EvalExecutionError::VerifierProcessFailure {
                stage: "reward archive"
            }) && matches!(cleanup.as_ref(), EvalExecutionError::PostTrialCleanupUncertain { .. })
    ));
    assert!(!failure.to_string().contains("private cleanup diagnostics"));
}

#[test]
fn nested_classified_cleanup_redacts_every_branch_and_preserves_typed_causes() {
    use crate::model::report::vocabulary::CauseCode;

    let inner = EvalExecutionError::CleanupFailure {
        primary: Box::new(EvalExecutionError::ClassifiedTrial(
            crate::docker::ClassifiedTrialFailure::new(
                CauseCode::ProviderFailure,
                "secret inner primary",
            ),
        )),
        cleanup: Box::new(EvalExecutionError::ProcessFailure(
            "secret inner cleanup".to_owned(),
        )),
    };
    let outer_cleanup = EvalExecutionError::ContainerTeardown {
        container: "secret container".to_owned(),
        reason: "secret outer cleanup".to_owned(),
    };
    let failure = super::combine_primary_and_cleanup::<()>(
        Err(inner),
        Err(outer_cleanup),
        "Docker resources",
    )
    .expect_err("the second cleanup cannot erase the nested primary");
    assert_eq!(failure.classified_trial_cause(), None);
    let EvalExecutionError::CleanupFailure { primary, cleanup } = &failure else {
        panic!("outer failure must retain primary and cleanup");
    };
    assert!(matches!(
        primary.as_ref(),
        EvalExecutionError::PostTrialCleanupUncertain { .. }
    ));
    let EvalExecutionError::CleanupFailure {
        primary: inner,
        cleanup: outer_removal,
    } = cleanup.as_ref()
    else {
        panic!("original trial and failed outer cleanup must remain inspectable");
    };
    assert!(matches!(
        outer_removal.as_ref(),
        EvalExecutionError::PostTrialCleanupUncertain { source }
            if matches!(source.as_ref(), EvalExecutionError::ContainerTeardown { .. })
    ));
    let EvalExecutionError::CleanupFailure {
        primary: inner_primary,
        cleanup: inner_cleanup,
    } = inner.as_ref()
    else {
        panic!("inner failure must retain primary and cleanup");
    };
    assert_eq!(
        inner_primary.classified_trial_cause(),
        Some(CauseCode::ProviderFailure)
    );
    assert!(matches!(
        inner_cleanup.as_ref(),
        EvalExecutionError::ProcessFailure(_)
    ));
    assert!(!failure.to_string().contains("secret"));

    let fatal = super::combine_primary_and_cleanup::<()>(
        Err(EvalExecutionError::InvalidRecipe("immutable identity")),
        Err(EvalExecutionError::ProcessFailure("raw cleanup".to_owned())),
        "Docker resources",
    )
    .expect_err("preflight failure remains fatal even with cleanup failure");
    assert_eq!(fatal.classified_trial_cause(), None);

    for cleanup in [
        EvalExecutionError::InvalidRecipe("cleanup invariant"),
        EvalExecutionError::InvalidWorkspace("secret workspace path".to_owned()),
        EvalExecutionError::UnsupportedEnforcement("cleanup policy"),
        EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::Cleanup,
            timeout: Duration::from_secs(1),
        },
        EvalExecutionError::CleanupFailure {
            primary: Box::new(EvalExecutionError::ProcessFailure(
                "secret intermediate cleanup".to_owned(),
            )),
            cleanup: Box::new(EvalExecutionError::InvalidWorkspace(
                "secret nested workspace".to_owned(),
            )),
        },
    ] {
        let error = super::combine_primary_and_cleanup::<()>(
            Err(EvalExecutionError::ClassifiedTrial(
                crate::docker::ClassifiedTrialFailure::new(
                    CauseCode::ProviderFailure,
                    "secret classified primary",
                ),
            )),
            Err(cleanup),
            "Docker resources",
        )
        .expect_err("cleanup invariant outranks the classified trial");
        assert_eq!(error.classified_trial_cause(), None);
        let EvalExecutionError::CleanupFailure { primary, cleanup } = &error else {
            panic!("fatal cleanup must retain both errors");
        };
        assert!(matches!(
            primary.as_ref(),
            EvalExecutionError::PostTrialCleanupUncertain { .. }
        ));
        let EvalExecutionError::CleanupFailure {
            primary: trial,
            cleanup: cleanup_error,
        } = cleanup.as_ref()
        else {
            panic!("classified trial and fatal cleanup must remain inspectable");
        };
        assert_eq!(
            trial.classified_trial_cause(),
            Some(CauseCode::ProviderFailure)
        );
        assert!(super::fatal_docker_cleanup_error(cleanup_error).is_some());
        assert!(!error.to_string().contains("secret"));
    }
}

#[test]
fn unconfirmed_post_attempt_remove_cannot_become_a_result() {
    let failed_removal = ImageCleanupRuntime {
        calls: RefCell::new(Vec::new()),
        fail_container: true,
        partial_create: false,
        advance_clock_on_remove: None,
    };
    let scored = super::finish_with_cleanup(
        Rc::new(SimClock::new()),
        &failed_removal,
        vec!["task".to_owned()],
        "aiperf-eval:trial",
        Ok(1.0),
    )
    .expect_err("a valid verifier score cannot hide unconfirmed removal");
    assert!(matches!(
        &scored,
        EvalExecutionError::PostTrialCleanupUncertain { source }
            if matches!(source.as_ref(), EvalExecutionError::ContainerTeardown { .. })
    ));
    assert_eq!(scored.classified_trial_cause(), None);
    assert_eq!(failed_removal.calls.borrow().len(), 1);

    let provider = super::finish_with_cleanup::<()>(
        Rc::new(SimClock::new()),
        &failed_removal,
        vec!["task".to_owned()],
        "aiperf-eval:trial",
        Err(EvalExecutionError::ClassifiedTrial(
            crate::docker::ClassifiedTrialFailure::new(
                CauseCode::ProviderFailure,
                "private provider failure",
            ),
        )),
    )
    .expect_err("provider failure plus unconfirmed removal stays fatal");
    assert_eq!(provider.classified_trial_cause(), None);
    let EvalExecutionError::CleanupFailure { primary, cleanup } = &provider else {
        panic!("trial and post-trial cleanup must both remain inspectable");
    };
    assert!(matches!(
        primary.as_ref(),
        EvalExecutionError::PostTrialCleanupUncertain { .. }
    ));
    assert!(matches!(
        cleanup.as_ref(),
        EvalExecutionError::CleanupFailure { primary, cleanup }
            if primary.classified_trial_cause() == Some(CauseCode::ProviderFailure)
                && matches!(cleanup.as_ref(), EvalExecutionError::PostTrialCleanupUncertain { .. })
    ));
    assert!(!provider.to_string().contains("private provider failure"));

    let spawn_failure = super::combine_primary_and_cleanup::<()>(
        Err(EvalExecutionError::ClassifiedTrial(
            crate::docker::ClassifiedTrialFailure::new(
                CauseCode::ProviderFailure,
                "private provider failure",
            ),
        )),
        Err(EvalExecutionError::ProcessSpawn(
            "private image-inspect executable".to_owned(),
        )),
        "Docker image cleanup",
    )
    .expect_err("failed image-inspect spawn and provider failure stay fatal");
    assert_eq!(spawn_failure.classified_trial_cause(), None);
    let EvalExecutionError::CleanupFailure { primary, cleanup } = &spawn_failure else {
        panic!("image-inspect failure must retain the classified trial");
    };
    assert!(matches!(
        primary.as_ref(),
        EvalExecutionError::PostTrialCleanupUncertain { source }
            if matches!(source.as_ref(), EvalExecutionError::ProcessSpawn(reason)
                if reason == "Docker command")
    ));
    assert!(matches!(
        cleanup.as_ref(),
        EvalExecutionError::CleanupFailure { primary, .. }
            if primary.classified_trial_cause() == Some(CauseCode::ProviderFailure)
    ));
    assert!(!spawn_failure.to_string().contains("private"));

    let confirmed_removal = ImageCleanupRuntime {
        calls: RefCell::new(Vec::new()),
        fail_container: false,
        partial_create: false,
        advance_clock_on_remove: None,
    };
    let score = super::finish_with_cleanup(
        Rc::new(SimClock::new()),
        &confirmed_removal,
        vec!["task".to_owned()],
        "aiperf-eval:trial",
        Ok(1.0),
    )
    .expect("confirmed cleanup preserves the valid score");
    assert_eq!(score, 1.0);
    let provider = super::finish_with_cleanup::<()>(
        Rc::new(SimClock::new()),
        &confirmed_removal,
        vec!["task".to_owned()],
        "aiperf-eval:trial",
        Err(EvalExecutionError::ClassifiedTrial(
            crate::docker::ClassifiedTrialFailure::new(
                CauseCode::ProviderFailure,
                "provider unavailable",
            ),
        )),
    )
    .expect_err("confirmed cleanup preserves a typed provider failure");
    assert_eq!(
        provider.classified_trial_cause(),
        Some(CauseCode::ProviderFailure)
    );
}

#[test]
fn post_verifier_cleanup_deadline_cannot_mint_invalid_verifier() {
    let clock = Rc::new(SimClock::new());
    let runtime = ImageCleanupRuntime {
        calls: RefCell::new(Vec::new()),
        fail_container: false,
        partial_create: false,
        advance_clock_on_remove: Some(clock.clone()),
    };
    let cleanup = super::remove_containers_with_deadline(
        clock,
        &runtime,
        vec!["task".to_owned(), "adapter".to_owned()],
    )
    .expect("first container removal consumes the shared cleanup deadline");
    assert!(matches!(
        &cleanup,
        EvalExecutionError::PostTrialCleanupUncertain { source }
            if matches!(source.as_ref(), EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Cleanup, ..
            })
    ));
    let error =
        super::combine_primary_and_cleanup(Ok(()), Err(cleanup), "Docker evaluation resources")
            .expect_err("a scored trial cannot silently ignore failed cleanup");
    assert_eq!(error.classified_trial_cause(), None);
    assert_eq!(runtime.calls.borrow().len(), 1);
    assert_eq!(
        EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::Verifier,
            timeout: Duration::from_secs(1),
        }
        .classified_trial_cause(),
        Some(CauseCode::VerifierFailed)
    );
}

#[test]
fn owned_image_cleanup_follows_confirmed_reverse_container_cleanup() {
    let runtime = ImageCleanupRuntime {
        calls: RefCell::new(Vec::new()),
        fail_container: false,
        partial_create: false,
        advance_clock_on_remove: None,
    };
    super::remove_containers_and_owned_image(
        Rc::new(SimClock::new()),
        &runtime,
        vec!["task".to_owned(), "adapter".to_owned()],
        "aiperf-eval:trial",
    )
    .expect("already absent containers and image are idempotent");
    assert_eq!(
        runtime.calls.into_inner(),
        vec![
            vec!["rm", "--force", "--volumes", "adapter"],
            vec!["rm", "--force", "--volumes", "task"],
            vec!["image", "rm", "--no-prune", "aiperf-eval:trial"],
        ]
    );
}
#[test]
fn owned_image_removal_requires_the_exact_trial_label() {
    assert!(
        confirm_owned_image_label(
            "aiperf-eval:trial",
            b"aiperf-eval:trial\n",
            "aiperf-eval:trial"
        )
        .is_ok()
    );
    assert!(matches!(
        confirm_owned_image_label("aiperf-eval:trial", b"foreign-trial\n", "aiperf-eval:trial"),
        Err(EvalExecutionError::ContainerTeardown { .. })
    ));
    assert!(
        confirm_owned_image_label("aiperf-eval:trial", b"<no value>\n", "aiperf-eval:trial")
            .is_err()
    );
}

#[test]
fn missing_owned_image_requires_an_exact_docker_diagnostic_without_output() {
    let tag = "aiperf-eval:trial";
    let diagnostic = b"Error response from daemon: No such image: aiperf-eval:trial\n";
    assert!(is_exact_missing_image_diagnostic(diagnostic, tag, b""));
    assert!(is_exact_missing_image_diagnostic(diagnostic, tag, b"\n"));
    assert!(is_exact_missing_image_diagnostic(diagnostic, tag, b"[]\n"));
    assert!(!is_exact_missing_image_diagnostic(
        diagnostic,
        tag,
        b"owned label\n"
    ));
    assert!(!is_exact_missing_image_diagnostic(
        b"Error response from daemon: No such image: aiperf-eval:other\n",
        tag,
        b"",
    ));
    assert!(!is_exact_missing_image_diagnostic(
        b"permission denied; No such image: aiperf-eval:trial\n",
        tag,
        b"",
    ));
}

#[test]
fn missing_image_accepts_the_daemons_familiar_short_docker_hub_name() {
    let digest = format!("sha256:{}", "a".repeat(64));
    let reference = format!("docker.io/library/alpine@{digest}");
    let diagnostic = format!("Error response from daemon: No such image: alpine@{digest}\n");
    assert!(is_exact_missing_image_diagnostic(
        diagnostic.as_bytes(),
        &reference,
        b"",
    ));
    assert!(!is_exact_missing_image_diagnostic(
        diagnostic.as_bytes(),
        "docker.io/library/other",
        b"",
    ));
    assert!(!is_exact_missing_image_diagnostic(
        diagnostic.as_bytes(),
        &reference,
        b"partial inspect output",
    ));

    let nested = "docker.io/library/distros/ubuntu";
    assert!(is_exact_missing_image_diagnostic(
        b"Error response from daemon: No such image: library/distros/ubuntu\n",
        nested,
        b"",
    ));
    assert!(!is_exact_missing_image_diagnostic(
        b"Error response from daemon: No such image: distros/ubuntu\n",
        nested,
        b"",
    ));
}

#[test]
fn owned_image_cleanup_never_removes_an_image_while_a_container_remains() {
    let runtime = ImageCleanupRuntime {
        calls: RefCell::new(Vec::new()),
        fail_container: true,
        partial_create: false,
        advance_clock_on_remove: None,
    };
    let result = super::remove_containers_and_owned_image(
        Rc::new(SimClock::new()),
        &runtime,
        vec!["task".to_owned()],
        "aiperf-eval:trial",
    );
    assert!(result.is_err());
    assert_eq!(
        runtime.calls.into_inner(),
        vec![vec!["rm", "--force", "--volumes", "task"]]
    );
}
