// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// The spawn retry covers only the transient host-pressure classes
/// observed under heavy host load; real refusals fail at once.
#[test]
fn spawn_classification_retries_only_transient_host_pressure() {
    assert!(
        super::spawn_failure_is_transient(&io::Error::from(io::ErrorKind::WouldBlock)),
        "EAGAIN (pid limit under load)"
    );
    assert!(
        super::spawn_failure_is_transient(&io::Error::from(io::ErrorKind::OutOfMemory)),
        "ENOMEM (overcommit under load)"
    );
    #[cfg(unix)]
    assert!(
        super::spawn_failure_is_transient(&io::Error::from_raw_os_error(libc::ETXTBSY)),
        "ETXTBSY (provider binary mid-replace)"
    );
    assert!(
        !super::spawn_failure_is_transient(&io::Error::from(io::ErrorKind::NotFound)),
        "ENOENT is a persistent refusal"
    );
    assert!(
        !super::spawn_failure_is_transient(&io::Error::from(io::ErrorKind::PermissionDenied)),
        "EACCES is a persistent refusal"
    );
}

#[cfg(unix)]
#[test]
fn spawn_host_command_retried_fails_a_missing_program_immediately() {
    let error =
        super::spawn_host_command_retried(&mut Command::new("/nonexistent/aiperf-no-such-program"))
            .expect_err("a missing program is a persistent refusal");
    assert_eq!(error.kind(), io::ErrorKind::NotFound);
    let calls = Cell::new(0);
    let error = super::retry_host_spawn::<()>(
        || {
            calls.set(calls.get() + 1);
            Err(io::Error::from(io::ErrorKind::NotFound))
        },
        || panic!("a persistent refusal must never back off"),
    )
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::NotFound);
    assert_eq!(calls.get(), 1);
}

#[test]
fn transient_spawn_retry_recovers_or_exhausts_exactly_six_attempts() {
    let calls = Cell::new(0);
    let waits = Cell::new(0);
    let result = super::retry_host_spawn(
        || {
            calls.set(calls.get() + 1);
            if calls.get() < 3 {
                Err(io::Error::from(io::ErrorKind::WouldBlock))
            } else {
                Ok(42)
            }
        },
        || waits.set(waits.get() + 1),
    )
    .unwrap();
    assert_eq!((result, calls.get(), waits.get()), (42, 3, 2));
    calls.set(0);
    waits.set(0);
    let error = super::retry_host_spawn::<()>(
        || {
            calls.set(calls.get() + 1);
            Err(io::Error::from(io::ErrorKind::WouldBlock))
        },
        || waits.set(waits.get() + 1),
    )
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
    assert_eq!((calls.get(), waits.get()), (6, 5));
}

/// Drives the async retry with scripted attempt outcomes on a paused clock and
/// reports `(outcome, attempts, virtual backoff ns)`.
async fn scripted_async_spawn(
    script: Vec<Result<u32, super::AsyncSpawnFailure>>,
) -> (io::Result<u32>, usize, i64) {
    let clock: Rc<dyn Clock> = crate::docker::test_clock::FixtureClock::new();
    let script = RefCell::new(script.into_iter());
    let calls = Cell::new(0);
    let started = clock.now_ns();
    let outcome = super::retry_host_spawn_async(&clock, || {
        calls.set(calls.get() + 1);
        script
            .borrow_mut()
            .next()
            .expect("the retry never exceeds its scripted attempts")
    })
    .await;
    (outcome, calls.get(), clock.now_ns() - started)
}

/// The async retry recovers a transient pre-child refusal after one injected
/// clock backoff per refusal, exhausts at exactly six attempts, fails a
/// persistent refusal at once, and never retries once a child existed — even
/// for a transient class — so a command never runs twice.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn async_spawn_retry_only_repeats_transient_refusals_that_created_no_child() {
    use super::AsyncSpawnFailure::{AfterChild, BeforeChild};
    let backoff = super::HOST_SPAWN_BACKOFF.as_nanos() as i64;
    let busy = || io::Error::from(io::ErrorKind::ExecutableFileBusy);

    let (outcome, calls, waited) = scripted_async_spawn(vec![
        Err(BeforeChild(busy())),
        Err(BeforeChild(busy())),
        Ok(7),
    ])
    .await;
    assert_eq!((outcome.unwrap(), calls, waited), (7, 3, 2 * backoff));

    let (outcome, calls, waited) =
        scripted_async_spawn((0..6).map(|_| Err(BeforeChild(busy()))).collect()).await;
    assert_eq!(
        outcome.unwrap_err().kind(),
        io::ErrorKind::ExecutableFileBusy
    );
    assert_eq!((calls, waited), (6, 5 * backoff));

    let (outcome, calls, waited) = scripted_async_spawn(vec![Err(BeforeChild(io::Error::from(
        io::ErrorKind::NotFound,
    )))])
    .await;
    assert_eq!(outcome.unwrap_err().kind(), io::ErrorKind::NotFound);
    assert_eq!(
        (calls, waited),
        (1, 0),
        "a persistent refusal never backs off"
    );

    let (outcome, calls, waited) = scripted_async_spawn(vec![Err(AfterChild(io::Error::from(
        io::ErrorKind::OutOfMemory,
    )))])
    .await;
    assert_eq!(outcome.unwrap_err().kind(), io::ErrorKind::OutOfMemory);
    assert_eq!(
        (calls, waited),
        (1, 0),
        "a failure after the child exists is final, never a second spawn"
    );
}

/// A real ETXTBSY reaches the retry as a pre-child refusal: while this test
/// holds the executable open for writing, every attempt is refused and the
/// retry exhausts after five injected-clock backoffs. Holding the writer makes
/// the refusal deterministic; a sibling test's forked child can only add
/// writers, never remove this one. Linux is the platform whose exec reliably
/// reports ETXTBSY for an executable open for writing.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn async_spawn_retry_classifies_a_held_writer_etxtbsy_as_retryable() {
    use std::os::unix::fs::PermissionsExt as _;

    let root = tempfile::tempdir().expect("script root");
    let script = root.path().join("fixture-cli");
    std::fs::write(&script, "#!/bin/sh\nexit 0\n").expect("script");
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
        .expect("executable script");
    let _writer = std::fs::OpenOptions::new()
        .write(true)
        .open(&script)
        .expect("held writer");
    let clock: Rc<dyn Clock> = crate::docker::test_clock::FixtureClock::new();
    let started = clock.now_ns();
    let error =
        super::spawn_host_command_retried_async(&mut tokio::process::Command::new(&script), &clock)
            .await
            .expect_err("a held writer refuses every exec");
    assert_eq!(error.raw_os_error(), Some(libc::ETXTBSY));
    assert_eq!(
        clock.now_ns() - started,
        5 * super::HOST_SPAWN_BACKOFF.as_nanos() as i64,
        "the std-spawn refusal was retried, not classified as after-child"
    );
}

#[test]
fn docker_cli_no_egress_profile_is_bound_to_the_actual_task_and_agent_network_plan() {
    let (_temporary, isolated) = imported_plan_with_network("no-network");
    let profile = docker_cli_native_graph_no_egress_profile(isolated.package.execution_plan())
        .expect("a fully no-network task can prove no adapter egress");
    assert!(matches!(
        profile.model_endpoint_isolation(),
        Some(ModelEndpointIsolationProof::NoAdapterEgress)
    ));

    let (_temporary, public) = imported_plan_with_network("public");
    assert!(matches!(
        docker_cli_native_graph_no_egress_profile(public.package.execution_plan()),
        Err(EvalExecutionError::UnsupportedEnforcement(
            "model endpoint isolation"
        ))
    ));
}

#[test]
fn bounded_compose_stop_forces_the_container_before_the_collection_deadline() {
    assert_eq!(
        compose_stop_arguments("main-container", Some(Duration::from_millis(200))),
        vec![
            "stop".to_owned(),
            "--time".to_owned(),
            "0".to_owned(),
            "main-container".to_owned(),
        ]
    );
    assert_eq!(
        compose_stop_arguments("main-container", Some(Duration::from_millis(1900))),
        vec![
            "stop".to_owned(),
            "--time".to_owned(),
            "0".to_owned(),
            "main-container".to_owned(),
        ]
    );
}

#[test]
fn bounded_remove_treats_concurrently_absent_resource_as_success() {
    let result = classify_bounded_remove_result(
        "exact-id",
        Err(EvalExecutionError::ProcessFailure("status".to_owned())),
        b"Error response from daemon: No such object: exact-id\n",
        DockerRemovalKind::Other,
    );
    assert_eq!(result, Ok(DockerRemoveStatus::Absent));
    assert_eq!(
        classify_bounded_remove_result(
            "aiperf-eval:trial",
            Err(EvalExecutionError::ProcessFailure("status".to_owned())),
            b"Error response from daemon: No such image: aiperf-eval:trial\n",
            DockerRemovalKind::Image,
        ),
        Ok(DockerRemoveStatus::Absent)
    );
    assert_eq!(
        classify_bounded_remove_result(
            "compose-owned-ids-fixture_cache",
            Err(EvalExecutionError::ProcessFailure("status".to_owned())),
            b"Error response from daemon: get compose-owned-ids-fixture_cache: no such volume\n",
            DockerRemovalKind::Volume,
        ),
        Ok(DockerRemoveStatus::Absent),
        "a volume already removed by Compose down is a successful idempotent cleanup"
    );
    let failed = classify_bounded_remove_result(
        "exact-id",
        Err(EvalExecutionError::ProcessFailure("status".to_owned())),
        b"permission denied",
        DockerRemovalKind::Other,
    );
    assert!(matches!(
        failed,
        Err(EvalExecutionError::ContainerTeardown { .. })
    ));
    for diagnostic in [
        b"Error response from daemon: No such container: another-id\n".as_slice(),
        b"permission denied; Error response from daemon: No such container: exact-id\n",
        b"Error response from daemon: No such container: exact-id\npermission denied\n",
        b"Error response from daemon: No such container\n",
        b"Error response from daemon: No such image: exact-id\n",
    ] {
        let removal = classify_bounded_remove_result(
            "exact-id",
            Err(EvalExecutionError::ProcessFailure("status".to_owned())),
            diagnostic,
            DockerRemovalKind::Other,
        )
        .map(|_| ())
        .expect_err("unrelated or mixed diagnostics cannot confirm requested absence");
        assert!(matches!(
            removal,
            EvalExecutionError::ContainerTeardown { .. }
        ));
        let scored = super::combine_primary_and_cleanup(
            Ok(1.0),
            Err(removal.clone()),
            "Docker evaluation resources",
        )
        .expect_err("invalid cleanup proof cannot publish a score");
        assert_eq!(scored.classified_trial_cause(), None);
        let provider = super::combine_primary_and_cleanup::<()>(
            Err(EvalExecutionError::ClassifiedTrial(
                crate::docker::ClassifiedTrialFailure::new(
                    CauseCode::ProviderFailure,
                    "private provider failure",
                ),
            )),
            Err(removal),
            "Docker evaluation resources",
        )
        .expect_err("invalid cleanup proof cannot publish a classified provider slot");
        assert_eq!(provider.classified_trial_cause(), None);
        assert!(!provider.to_string().contains("private provider failure"));
    }
}

#[test]
fn forced_removal_requires_exact_container_absence_after_inspect_failure() {
    let container = "requested-container";
    let exact = format!("Error response from daemon: No such container: {container}\n");
    super::confirm_removed_container_absent(container, false, &[], exact.as_bytes())
        .expect("matching failed inspect proves absence after removal");
    super::confirm_removed_container_absent(container, false, b"[]\n", exact.as_bytes())
        .expect("Docker's empty inspect array also proves exact absence");
    for diagnostic in [
        "Error response from daemon: permission denied\n".to_owned(),
        "Error response from daemon: No such container: another-container\n".to_owned(),
        format!("{exact}Error response from daemon: transport failed\n"),
        exact.trim_end().to_owned(),
    ] {
        let error =
            super::confirm_removed_container_absent(container, false, &[], diagnostic.as_bytes())
                .expect_err("an unrelated inspect failure cannot prove container removal");
        assert!(matches!(
            error,
            EvalExecutionError::ContainerTeardown { .. }
        ));
    }
    for (is_success, output) in [
        (false, b"partial".as_slice()),
        (false, b"[]\npartial".as_slice()),
        (true, &b""[..]),
    ] {
        assert!(matches!(
            super::confirm_removed_container_absent(
                container,
                is_success,
                output,
                exact.as_bytes(),
            ),
            Err(EvalExecutionError::ContainerTeardown { .. })
        ));
    }
}

#[test]
fn docker_output_redaction_covers_cross_overlaps_in_both_secret_orderings() {
    for (first, second) in [("abcd", "cdEFG"), ("cdEFG", "abcd")] {
        let secrets = BTreeMap::from([
            (
                "FIRST".to_owned(),
                super::super::super::SecretValue::new(first),
            ),
            (
                "SECOND".to_owned(),
                super::super::super::SecretValue::new(second),
            ),
        ]);
        assert_eq!(
            redact_docker_output(b"before abcdEFG after".to_vec(), &secrets).unwrap(),
            b"before [REDACTED] after"
        );
    }
}

#[test]
fn docker_output_redaction_preserves_disjoint_matches_and_ignores_empty_secrets() {
    let secrets = BTreeMap::from([
        (
            "FIRST".to_owned(),
            super::super::super::SecretValue::new("abcd"),
        ),
        (
            "SECOND".to_owned(),
            super::super::super::SecretValue::new("cdEFG"),
        ),
        (
            "EMPTY".to_owned(),
            super::super::super::SecretValue::new(""),
        ),
    ]);
    for (input, expected) in [
        ("abcdcdEFG", "[REDACTED][REDACTED]"),
        ("abcd/cdEFG", "[REDACTED]/[REDACTED]"),
        ("unrelated cdEF", "unrelated cdEF"),
        ("", ""),
    ] {
        assert_eq!(
            redact_docker_output(input.as_bytes().to_vec(), &secrets).unwrap(),
            expected.as_bytes()
        );
    }
}

#[test]
fn docker_output_redaction_cross_overlap_respects_output_cap() {
    let secrets = BTreeMap::from([
        (
            "FIRST".to_owned(),
            super::super::super::SecretValue::new("abcd"),
        ),
        (
            "SECOND".to_owned(),
            super::super::super::SecretValue::new("cdEFG"),
        ),
    ]);
    let mut input =
        vec![b'x'; crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES - b"[REDACTED]".len()];
    input.extend_from_slice(b"abcdEFG");
    let redacted = redact_docker_output(input.clone(), &secrets).unwrap();
    assert_eq!(
        redacted.len(),
        crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES
    );
    assert!(redacted.ends_with(b"[REDACTED]"));
    input.push(b'x');
    assert!(matches!(
        redact_docker_output(input, &secrets),
        Err(EvalExecutionError::ProcessFailure(message))
            if message == "docker command output exceeds the maximum size"
    ));
}

#[test]
fn docker_output_redaction_caps_repeated_identical_single_byte_secrets_without_recursing() {
    let replacement = b"[REDACTED]";
    let repetitions = crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES / replacement.len();
    let remainder = crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES % replacement.len();
    let secrets = BTreeMap::from([
        (
            "FIRST".to_owned(),
            super::super::super::SecretValue::new("E"),
        ),
        (
            "SECOND".to_owned(),
            super::super::super::SecretValue::new("E"),
        ),
    ]);
    let mut output = vec![b'E'; repetitions];
    output.extend_from_slice(&vec![b'x'; remainder]);
    let mut expected = replacement.repeat(repetitions);
    expected.extend_from_slice(&vec![b'x'; remainder]);

    let redacted =
        redact_docker_output(output, &secrets).expect("redaction output at the cap remains valid");

    assert_eq!(
        redacted.len(),
        crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES
    );
    assert_eq!(redacted, expected);
}

#[test]
fn unbounded_docker_exec_discards_stdout_and_bounds_stderr() {
    let mut command = Command::new("sh");
    command.args([
        "-c",
        "head -c 1048577 /dev/zero; head -c 1048577 /dev/zero >&2; exit 1",
    ]);

    let error = run_docker_exec_without_deadline(
        crate::docker::test_clock::FixtureClock::new(),
        command,
        "test-container",
        EvalExecutionPhase::Agent,
        &Default::default(),
    )
    .expect_err("Docker exec diagnostics must remain bounded");

    assert!(matches!(
        error,
        EvalExecutionError::ProcessFailure(message)
            if message.contains("docker command output exceeds the maximum size")
                && message.contains("status=exit status: 1")
                && message.contains("target=\"test-container\"")
    ));
}

#[test]
fn unbounded_docker_exec_success_ignores_oversized_stderr() {
    let mut command = Command::new("sh");
    command.args(["-c", "head -c 1048577 /dev/zero >&2; exit 0"]);
    run_docker_exec_without_deadline(
        crate::docker::test_clock::FixtureClock::new(),
        command,
        "test-container",
        EvalExecutionPhase::Agent,
        &Default::default(),
    )
    .expect("diagnostic output limits must not turn a successful exec into failure");
}

#[test]
fn unbounded_docker_exec_failure_reports_redacted_stderr_and_status() {
    let mut command = Command::new("sh");
    command.args(["-c", "printf 'lookup failed: known-secret\\n' >&2; exit 7"]);
    let secrets = BTreeMap::from([(
        "TOKEN".to_owned(),
        super::super::super::SecretValue::new("known-secret"),
    )]);
    let error = run_docker_exec_without_deadline(
        crate::docker::test_clock::FixtureClock::new(),
        command,
        "test-container",
        EvalExecutionPhase::Agent,
        &secrets,
    )
    .expect_err("nonzero exit must retain redacted diagnostics");
    assert!(matches!(
        error,
        EvalExecutionError::ProcessFailure(message)
            if message.contains("status=exit status: 7; stderr=lookup failed: [REDACTED]")
                && !message.contains("known-secret")
    ));
}

#[test]
fn captured_verifier_reward_failure_surfaces_the_redacted_stderr() {
    let output = DockerExecOutput::new(
        0,
        Vec::new(),
        b"AssertionError: build marker mismatch\n".to_vec(),
    );
    let error = EvalExecutionError::ClassifiedTrial(crate::docker::ClassifiedTrialFailure::new(
        CauseCode::VerifierFailed,
        "Docker verifier reward is missing or invalid",
    ));
    let annotated = super::annotate_verifier_reward_failure_with_output(error, Some(&output));
    assert_eq!(
        annotated.to_string(),
        "trial failed: Docker verifier reward is missing or invalid; verifier stderr (redacted): AssertionError: build marker mismatch"
    );
}

#[test]
fn captured_verifier_reward_failure_leaves_non_reward_errors_untouched() {
    let output = DockerExecOutput::new(0, Vec::new(), b"noise\n".to_vec());
    let timeout = EvalExecutionError::Timeout {
        phase: EvalExecutionPhase::Verifier,
        timeout: std::time::Duration::from_secs(20),
    };
    let annotated = super::annotate_verifier_reward_failure_with_output(timeout, Some(&output));
    assert!(matches!(annotated, EvalExecutionError::Timeout { .. }));
}

#[test]
fn captured_verifier_reward_failure_ignores_an_empty_capture() {
    let output = DockerExecOutput::new(0, Vec::new(), Vec::new());
    let error = EvalExecutionError::ClassifiedTrial(crate::docker::ClassifiedTrialFailure::new(
        CauseCode::VerifierFailed,
        "Docker verifier reward is missing or invalid",
    ));
    let annotated = super::annotate_verifier_reward_failure_with_output(error, Some(&output));
    assert_eq!(
        annotated.to_string(),
        "trial failed: Docker verifier reward is missing or invalid"
    );
}

#[test]
fn docker_exec_diagnostic_redacts_resolved_secret_values() {
    let secret = "actual-secret-value";
    let diagnostic = redact_docker_output(
        format!("agent command wrote {secret} to standard error").into_bytes(),
        &std::collections::BTreeMap::from([(
            "TOKEN".to_owned(),
            super::super::super::SecretValue::new(secret),
        )]),
    )
    .unwrap();
    let diagnostic = String::from_utf8(diagnostic).unwrap();

    assert!(diagnostic.contains("[REDACTED]"));
    assert!(!diagnostic.contains(secret));
}
