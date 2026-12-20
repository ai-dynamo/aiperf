// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Compose lookup identities must survive exact command-authority admission.

use crate::docker_integration::process_fixture::write_executable_shim;
use crate::execution::contracts::execution::{
    AUTHORITY_SOURCE_DIRECTORY, AUTHORITY_TARGET, ComposeProjectId, DockerComposeArchiveRequest,
    DockerComposeConfigRequest, DockerComposeUpRequest, DockerCopyRequest, DockerExecRequest,
    DockerPushRequest, DockerRemoveRequest, DockerRuntime,
};
use crate::model::wire::execution_error::{EvalExecutionError, EvalExecutionPhase};
use aiperf_core::clock::RealClock;
use aiperf_eval::docker::process_probe::{
    compose_ownership_filters, compose_service_container, validate_authority_inspect,
};
use aiperf_eval::docker::{
    DockerCliRuntime, append_authority_mounts, command_authority_available,
    docker_container_ids_by_label,
};
use std::{collections::BTreeMap, fs, process::Command, time::Duration};

#[test]
fn compose_lookup_returns_the_full_id_required_by_authority_admission() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\ntest \"$1\" = container && test \"$2\" = ls || exit 97\nprintf '%s\\n' \"$@\" > \"$AIPERF_TEST_SHIM_LOG\"\ncase \" $* \" in\n  *' --no-trunc '*) printf '%s\\n' aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ;;\n  *) printf '%s\\n' aaaaaaaaaaaa ;;\nesac\n",
    );
    let log = temporary.path().join("invocations");
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    let project = ComposeProjectId::new("compose-identity-fixture").unwrap();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_lookup_returns_the_full_id_required_by_authority_admission)
        ),
        &[
            ("PATH", Some(child_path.as_str())),
            ("AIPERF_TEST_SHIM_LOG", log.to_str()),
        ],
    ) {
        return;
    }
    let service = crate::model::wire::plan::ComposeServiceName::main();
    let container = compose_service_container(
        RealClock::new(),
        &project,
        &service,
        EvalExecutionPhase::CollectionHook,
        Some(Duration::from_secs(5)),
    )
    .unwrap();
    assert_eq!(container, "a".repeat(64));
    let arguments = fs::read_to_string(std::env::var_os("AIPERF_TEST_SHIM_LOG").unwrap()).unwrap();
    let arguments = arguments.lines().collect::<Vec<_>>();
    assert!(arguments.contains(&"--no-trunc"));
    for filter in compose_ownership_filters(&project)
        .into_iter()
        .chain(["label=com.docker.compose.service=main".to_owned()])
    {
        assert!(
            arguments
                .windows(2)
                .any(|pair| pair == ["--filter", filter.as_str()])
        );
    }

    if !command_authority_available() {
        return;
    }
    append_authority_mounts(&mut Vec::new(), temporary.path(), None).unwrap();
    let mut inspect = serde_json::json!({
        "Name": "/compose-identity-fixture-main-1",
        "Id": container,
        "State": {"Running": true},
        "HostConfig": {"Privileged": false, "PidMode": "", "CapAdd": null},
        "Mounts": [{
            "Type": "bind",
            "Source": temporary.path().canonicalize().unwrap().join(AUTHORITY_SOURCE_DIRECTORY),
            "Destination": AUTHORITY_TARGET,
            "RW": false
        }]
    });
    let admit = |value: &serde_json::Value, identity: &str| {
        validate_authority_inspect(&serde_json::to_vec(value).unwrap(), identity)
    };
    assert!(admit(&inspect, &container).is_ok());
    assert!(admit(&inspect, &container[..12]).is_err());
    assert!(admit(&inspect, &"b".repeat(64)).is_err());
    inspect["Mounts"][0]["RW"] = serde_json::json!(true);
    assert!(admit(&inspect, &container).is_err());
}

#[test]
#[cfg(unix)]
fn compose_lookup_without_deadline_does_not_inherit_stdin() {
    use std::os::fd::AsRawFd;

    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\nif IFS= read -r unexpected; then printf 'inherited stdin: %s\\n' \"$unexpected\" >&2; exit 97; fi\nprintf '%s\\n' aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    let fixture_stdin = temporary.path().join("stdin");
    fs::write(&fixture_stdin, b"inherited-stdin\n").unwrap();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_lookup_without_deadline_does_not_inherit_stdin)
        ),
        &[
            ("PATH", Some(child_path.as_str())),
            ("AIPERF_TEST_STDIN", fixture_stdin.to_str()),
        ],
    ) {
        return;
    }

    // ran_in_child isolates this descriptor replacement from every sibling test.
    // Keeping the fixture open gives an inherited-stdin regression concrete data
    // to read instead of relying on the test runner's stdin happening to be EOF.
    let fixture = fs::File::open(std::env::var_os("AIPERF_TEST_STDIN").unwrap()).unwrap();
    let saved_stdin = unsafe { libc::dup(libc::STDIN_FILENO) };
    assert!(saved_stdin >= 0, "save test stdin");
    assert_eq!(
        unsafe { libc::dup2(fixture.as_raw_fd(), libc::STDIN_FILENO) },
        libc::STDIN_FILENO,
        "install fixture stdin"
    );
    let result = compose_service_container(
        RealClock::new(),
        &ComposeProjectId::new("compose-stdin-fixture").unwrap(),
        &crate::model::wire::plan::ComposeServiceName::main(),
        EvalExecutionPhase::CollectionHook,
        None,
    );
    assert_eq!(
        unsafe { libc::dup2(saved_stdin, libc::STDIN_FILENO) },
        libc::STDIN_FILENO,
        "restore test stdin"
    );
    assert_eq!(unsafe { libc::close(saved_stdin) }, 0, "close saved stdin");
    assert_eq!(result.unwrap(), "a".repeat(64));
}

#[test]
#[cfg(unix)]
fn compose_lookup_without_deadline_rejects_oversized_stdout() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\ndd if=/dev/zero bs=1048577 count=1 2>/dev/null\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_lookup_without_deadline_rejects_oversized_stdout)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let error = compose_service_container(
        RealClock::new(),
        &ComposeProjectId::new("compose-overflow-fixture").unwrap(),
        &crate::model::wire::plan::ComposeServiceName::main(),
        EvalExecutionPhase::CollectionHook,
        None,
    )
    .expect_err("stdout must remain bounded without a caller deadline");
    assert!(
        error
            .to_string()
            .contains("docker command output exceeds the maximum size"),
        "{error}"
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn compose_lookup_without_deadline_terminates_descendant_holding_pipes() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\nprintf '%s\\n' aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nsleep 60 &\nchild=$!\nread -r stat < \"/proc/$child/stat\"\nprintf '%s\\n' \"$stat\" > \"$AIPERF_TEST_SHIM_LOG\"\nexit 0\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    let marker = temporary.path().join("descendant-stat");
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_lookup_without_deadline_terminates_descendant_holding_pipes)
        ),
        &[
            ("PATH", Some(child_path.as_str())),
            ("AIPERF_TEST_SHIM_LOG", marker.to_str()),
        ],
    ) {
        return;
    }

    let error = compose_service_container(
        RealClock::new(),
        &ComposeProjectId::new("compose-held-pipes-fixture").unwrap(),
        &crate::model::wire::plan::ComposeServiceName::main(),
        EvalExecutionPhase::CollectionHook,
        None,
    )
    .expect_err("an exited parent with inherited open pipes must hit the pipe watchdog");
    assert!(
        error.to_string().contains("left output pipes open"),
        "{error}"
    );

    let original = fs::read_to_string(std::env::var_os("AIPERF_TEST_SHIM_LOG").unwrap()).unwrap();
    let pid = original.split_ascii_whitespace().next().unwrap();
    let start = |stat: &str| {
        stat.rsplit_once(") ")
            .unwrap()
            .1
            .split_ascii_whitespace()
            .nth(19)
            .unwrap()
            .to_owned()
    };
    for _ in 0..500 {
        match fs::read_to_string(format!("/proc/{pid}/stat")) {
            Ok(current) if start(&current) != start(&original) => return,
            Ok(current) => {
                let state = current
                    .rsplit_once(") ")
                    .unwrap()
                    .1
                    .split_ascii_whitespace()
                    .next()
                    .unwrap();
                if state == "Z" {
                    return;
                }
                // Process-group termination is observed on a later scheduler
                // transition. Keep the bounded poll instead of rejecting a
                // descendant whose kill is already in flight.
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound
                    || error.raw_os_error() == Some(libc::ESRCH) =>
            {
                return;
            }
            Err(error) => panic!("could not observe descendant {pid}: {error}"),
        }
    }
    panic!("descendant {pid} did not stop executing after process-group cleanup");
}

#[test]
fn compose_lookup_failure_keeps_the_redacted_daemon_diagnostic() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\nprintf 'daemon refused: password=PRIVATE-CANARY\\n' >&2\nexit 23\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_lookup_failure_keeps_the_redacted_daemon_diagnostic)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let project = ComposeProjectId::new("compose-diagnostic-fixture").unwrap();
    let service = crate::model::wire::plan::ComposeServiceName::main();
    for deadline in [Some(Duration::from_secs(5)), None] {
        let error = compose_service_container(
            RealClock::new(),
            &project,
            &service,
            EvalExecutionPhase::CollectionHook,
            deadline,
        )
        .expect_err("the failing daemon diagnostic must reach the caller");
        let EvalExecutionError::ProcessFailure(message) = error else {
            panic!("expected ProcessFailure, got {error:?}");
        };
        assert!(message.contains("docker container"), "{message}");
        assert!(
            message.contains("target=\"compose-diagnostic-fixture\""),
            "{message}"
        );
        assert!(message.contains("daemon refused:"), "{message}");
        assert!(message.contains("<redacted>"), "{message}");
        assert!(!message.contains("PRIVATE-CANARY"), "{message}");
    }
}

#[test]
fn compose_lookup_failure_redacts_before_the_diagnostic_cut() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    // A raw 4096-byte cut of this stream ends right after the password, before
    // `@host`. The complete credential must be redacted before the diagnostic
    // is cut: a cut first leaves URL userinfo redaction unable to recognize it.
    let credential_prefix = "https://user:PRIVATE-CANARY";
    let padding = "x".repeat(4096 - credential_prefix.len());
    let shim = format!(
        "#!/bin/sh\nprintf '%s' '{padding}' >&2\nprintf 'https://user:PRIVATE-CANARY@example.invalid\\n' >&2\nexit 23\n"
    );
    write_executable_shim(&bin.join("docker"), &shim);
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_lookup_failure_redacts_before_the_diagnostic_cut)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let project = ComposeProjectId::new("compose-diagnostic-cut-fixture").unwrap();
    let service = crate::model::wire::plan::ComposeServiceName::main();
    for deadline in [Some(Duration::from_secs(5)), None] {
        let error = compose_service_container(
            RealClock::new(),
            &project,
            &service,
            EvalExecutionPhase::CollectionHook,
            deadline,
        )
        .expect_err("the failing daemon diagnostic must reach the caller");
        let message = error.to_string();
        assert!(!message.contains("PRIVATE-CANARY"), "{message}");
        assert!(message.contains("<redacted>@example.invalid"), "{message}");
    }
}

#[test]
fn compose_config_failure_keeps_the_redacted_diagnostic_and_preflight_identity() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\ntest \"$COMPOSE_DISABLE_ENV_FILE\" = 1 || exit 96\nprintf 'configuration failed: password=PRIVATE-CANARY\\n' >&2\nexit 23\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_config_failure_keeps_the_redacted_diagnostic_and_preflight_identity)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let project = ComposeProjectId::new("compose-config-diagnostic-fixture").unwrap();
    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let compose = runtime.compose_runtime().unwrap();
    for deadline in [Some(Duration::from_secs(5)), None] {
        let mut request = DockerComposeConfigRequest::new(
            project.clone(),
            temporary.path(),
            b"services: {}\n".to_vec(),
            temporary.path().join("overlay.yaml"),
        );
        if let Some(deadline) = deadline {
            request = request.with_deadline(deadline);
        }
        let error = compose
            .compose_config(&request)
            .expect_err("Compose configuration stderr must reach the caller");
        let message = error.to_string();
        assert!(message.contains("docker compose"), "{message}");
        assert!(!message.contains("docker exec"), "{message}");
        assert!(message.contains("healthcheck"), "{message}");
        assert!(
            message.contains("compose-config-diagnostic-fixture"),
            "{message}"
        );
        assert!(message.contains("configuration failed:"), "{message}");
        assert!(message.contains("<redacted>"), "{message}");
        assert!(!message.contains("PRIVATE-CANARY"), "{message}");
    }
}

#[test]
fn compose_no_deadline_failure_withholds_oversized_stderr() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\nprintf 'password=PRIVATE-CANARY\\n' >&2\ndd if=/dev/zero bs=1048577 count=1 >&2 2>/dev/null\nexit 23\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_no_deadline_failure_withholds_oversized_stderr)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let project = ComposeProjectId::new("compose-overflow-diagnostic-fixture").unwrap();
    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let compose = runtime.compose_runtime().unwrap();
    let request = DockerComposeConfigRequest::new(
        project,
        temporary.path(),
        b"services: {}\n".to_vec(),
        temporary.path().join("overlay.yaml"),
    );
    let error = compose
        .compose_config(&request)
        .expect_err("oversized Compose stderr must fail closed without an unbounded capture");
    let message = error.to_string();
    assert!(
        message.contains(
            "<withheld: docker command output exceeds the maximum size or could not be read>"
        ),
        "{message}"
    );
    assert!(!message.contains("PRIVATE-CANARY"), "{message}");
}

#[test]
#[cfg(unix)]
fn verifier_install_no_deadline_failure_withholds_oversized_stderr() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\nprintf 'password=PRIVATE-CANARY\\n' >&2\ndd if=/dev/zero bs=1048577 count=1 >&2 2>/dev/null\nexit 23\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(verifier_install_no_deadline_failure_withholds_oversized_stderr)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let error = runtime
        .install_verifier_tests("verifier-overflow-fixture", temporary.path(), None)
        .expect_err("oversized verifier-install stderr must not be buffered");
    let message = error.to_string();
    assert!(
        message.contains(
            "<withheld: docker command output exceeds the maximum size or could not be read>"
        ),
        "{message}"
    );
    assert!(message.contains("docker cp"), "{message}");
    assert!(message.contains("verifier"), "{message}");
    assert!(!message.contains("PRIVATE-CANARY"), "{message}");
}

#[test]
#[cfg(unix)]
fn workdir_inspection_without_deadline_rejects_oversized_stdout() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\ntest \"$1\" = container && test \"$2\" = inspect || exit 97\ndd if=/dev/zero bs=1048577 count=1 2>/dev/null\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(workdir_inspection_without_deadline_rejects_oversized_stdout)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let error = runtime
        .container_workdir("workdir-overflow-fixture")
        .expect_err("stdout must be bounded before workdir parsing");
    assert!(
        error
            .to_string()
            .contains("docker command output exceeds the maximum size"),
        "{error}"
    );
}

#[test]
fn compose_up_discards_verbose_stdout_and_retains_failure_stderr() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\ntest \"$COMPOSE_DISABLE_ENV_FILE\" = 1 || exit 96\nif IFS= read -r unexpected; then exit 97; fi\nif [ -f \"$AIPERF_TEST_SHIM_FAIL\" ]; then printf 'startup failed: password=PRIVATE-CANARY\\n' >&2; exit 23; fi\ndd if=/dev/zero bs=1048576 count=2 2>/dev/null\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    let failure = temporary.path().join("fail-startup");
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_up_discards_verbose_stdout_and_retains_failure_stderr)
        ),
        &[
            ("PATH", Some(child_path.as_str())),
            ("AIPERF_TEST_SHIM_FAIL", failure.to_str()),
        ],
    ) {
        return;
    }
    let failure = std::path::PathBuf::from(std::env::var_os("AIPERF_TEST_SHIM_FAIL").unwrap());
    let project = ComposeProjectId::new("compose-startup-fixture").unwrap();
    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let compose = runtime.compose_runtime().unwrap();

    for deadline in [Some(Duration::from_secs(5)), None] {
        let mut request = DockerComposeUpRequest::new(project.clone(), temporary.path());
        if let Some(deadline) = deadline {
            request = request.with_deadline(deadline);
        }
        compose.compose_up(&request).unwrap_or_else(|error| {
            panic!("verbose healthy Compose output must not fail the run: {error}")
        });
    }

    fs::write(failure, "").unwrap();
    let error = compose
        .compose_up(
            &DockerComposeUpRequest::new(project.clone(), temporary.path())
                .with_deadline(Duration::from_secs(5)),
        )
        .expect_err("Compose startup stderr must reach the caller");
    let message = error.to_string();
    assert!(message.contains("docker compose"), "{message}");
    assert!(message.contains("healthcheck"), "{message}");
    assert!(message.contains("startup failed:"), "{message}");
    assert!(message.contains("<redacted>"), "{message}");
    assert!(!message.contains("PRIVATE-CANARY"), "{message}");
}

#[test]
fn docker_command_failures_keep_redacted_diagnostics_and_command_identity() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\nprintf 'provider failed: password=PRIVATE-CANARY\\n' >&2\nexit 23\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(docker_command_failures_keep_redacted_diagnostics_and_command_identity)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let assert_diagnostic =
        |error: EvalExecutionError, command: &str, phase: &str, target: &str| {
            let message = error.to_string();
            assert!(message.contains(command), "{message}");
            assert!(message.contains(phase), "{message}");
            assert!(message.contains(target), "{message}");
            assert!(message.contains("provider failed:"), "{message}");
            assert!(message.contains("<redacted>"), "{message}");
            assert!(!message.contains("PRIVATE-CANARY"), "{message}");
        };
    for deadline in [Some(Duration::from_secs(5)), None] {
        let mut copy = DockerCopyRequest::new(["cp", "source", "destination"]);
        if let Some(deadline) = deadline {
            copy = copy.with_deadline(deadline);
        }
        assert_diagnostic(
            runtime.copy(&copy).unwrap_err(),
            "docker cp",
            "collection hook",
            "Docker file transfer",
        );

        let mut push = DockerPushRequest::new(["push", "example.invalid/image:tag"])
            .with_docker_config(temporary.path());
        if let Some(deadline) = deadline {
            push = push.with_deadline(deadline);
        }
        assert_diagnostic(
            runtime.push_image(&push).unwrap_err(),
            "docker push",
            "collection hook",
            "task image publication",
        );

        let exec = DockerExecRequest::new(
            "exec-diagnostic-fixture",
            ["true"],
            BTreeMap::new(),
            BTreeMap::new(),
        )
        .with_phase(EvalExecutionPhase::Agent, None, None, "", deadline);
        assert_diagnostic(
            runtime.exec(&exec).unwrap_err(),
            "docker exec",
            "agent",
            "exec-diagnostic-fixture",
        );

        #[cfg(unix)]
        assert_diagnostic(
            runtime
                .install_verifier_tests("verifier-install-fixture", temporary.path(), deadline)
                .unwrap_err(),
            "docker cp",
            "verifier",
            "verifier-install-fixture",
        );
    }

    let removal = runtime
        .remove(&DockerRemoveRequest::new(["container", "rm", "fixture"]))
        .unwrap_err()
        .to_string();
    assert!(removal.contains("docker remove Docker lease:"), "{removal}");
    assert!(removal.contains("<redacted>"), "{removal}");
    assert!(!removal.contains("PRIVATE-CANARY"), "{removal}");

    let mut archive = runtime
        .copy_archive("archive-fixture", "reward.json")
        .unwrap();
    let archive_error = std::io::Read::read_to_end(&mut archive, &mut Vec::new()).unwrap_err();
    assert_diagnostic(
        EvalExecutionError::ArtifactCollection(archive_error.to_string()),
        "docker cp",
        "collection hook",
        "archive-fixture",
    );
    assert_diagnostic(
        runtime
            .copy_archive_bounded(
                "bounded-archive-fixture",
                "reward.json",
                Duration::from_secs(5),
            )
            .map(|_| ())
            .unwrap_err(),
        "docker cp",
        "collection hook",
        "bounded-archive-fixture",
    );
}

fn write_oversized_output_shim(bin: &std::path::Path) {
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\nprintf 'password=PRIVATE-CANARY\\n'\ndd if=/dev/zero bs=1048577 count=1 2>/dev/null\nprintf 'password=PRIVATE-CANARY\\n' >&2\ndd if=/dev/zero bs=1048577 count=1 >&2 2>/dev/null\nexit 23\n",
    );
}

fn assert_oversized_output_withheld(error: EvalExecutionError, command: &str, target: &str) {
    let message = error.to_string();
    assert!(
        message.contains(
            "<withheld: docker command output exceeds the maximum size or could not be read>"
        ),
        "{message}"
    );
    assert!(message.contains(command), "{message}");
    assert!(message.contains(target), "{message}");
    assert!(!message.contains("PRIVATE-CANARY"), "{message}");
}

#[test]
fn docker_copy_no_deadline_failure_withholds_oversized_output() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_oversized_output_shim(&bin);
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(docker_copy_no_deadline_failure_withholds_oversized_output)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let error = runtime
        .copy(&DockerCopyRequest::new(["cp", "source", "destination"]))
        .expect_err("oversized copy output must be bounded and withheld");
    assert_oversized_output_withheld(error, "docker cp", "Docker file transfer");
}

#[test]
fn docker_push_no_deadline_failure_withholds_oversized_output() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_oversized_output_shim(&bin);
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(docker_push_no_deadline_failure_withholds_oversized_output)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let error = runtime
        .push_image(
            &DockerPushRequest::new(["push", "example.invalid/image:tag"])
                .with_docker_config(temporary.path()),
        )
        .expect_err("oversized push output must be bounded and withheld");
    assert_oversized_output_withheld(error, "docker push", "task image publication");
}

#[test]
#[cfg(unix)]
fn streamed_archives_without_deadlines_do_not_inherit_stdin() {
    use std::os::fd::AsRawFd;

    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\nif IFS= read -r unexpected; then printf 'inherited stdin: %s\\n' \"$unexpected\" >&2; exit 97; fi\nif [ \"$1\" = container ] && [ \"$2\" = ls ]; then printf '%s\\n' aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa; exit 0; fi\nif [ \"$1\" = cp ]; then printf 'streamed-archive'; exit 0; fi\nexit 98\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    let fixture_stdin = temporary.path().join("stdin");
    fs::write(&fixture_stdin, b"inherited-stdin\n").unwrap();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(streamed_archives_without_deadlines_do_not_inherit_stdin)
        ),
        &[
            ("PATH", Some(child_path.as_str())),
            ("AIPERF_TEST_STDIN", fixture_stdin.to_str()),
        ],
    ) {
        return;
    }

    let fixture = fs::File::open(std::env::var_os("AIPERF_TEST_STDIN").unwrap()).unwrap();
    let saved_stdin = unsafe { libc::dup(libc::STDIN_FILENO) };
    assert!(saved_stdin >= 0, "save test stdin");
    assert_eq!(
        unsafe { libc::dup2(fixture.as_raw_fd(), libc::STDIN_FILENO) },
        libc::STDIN_FILENO,
        "install fixture stdin"
    );
    let result = (|| {
        let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
        let mut direct = runtime.copy_archive("direct-archive-stdin-fixture", "reward.json")?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut direct, &mut bytes)
            .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
        assert_eq!(bytes, b"streamed-archive");

        let compose = runtime.compose_runtime().unwrap();
        let mut composed = compose.compose_copy_archive(&DockerComposeArchiveRequest::new(
            ComposeProjectId::new("compose-archive-stdin-fixture").unwrap(),
            crate::model::wire::plan::ComposeServiceName::main(),
            "reward.json",
        ))?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut composed, &mut bytes)
            .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
        assert_eq!(bytes, b"streamed-archive");
        Ok::<(), EvalExecutionError>(())
    })();
    assert_eq!(
        unsafe { libc::dup2(saved_stdin, libc::STDIN_FILENO) },
        libc::STDIN_FILENO,
        "restore test stdin"
    );
    assert_eq!(unsafe { libc::close(saved_stdin) }, 0, "close saved stdin");
    result.unwrap();
}

#[test]
fn archive_image_and_removal_failures_redact_before_the_diagnostic_cut() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    // A raw 4096-byte cut of this stream ends right after the password, before
    // `@host`. These failures also decide exact absence from the same capture,
    // so the reported diagnostic must redact the complete capture before its
    // display cut rather than a raw prefix.
    let credential_prefix = "https://user:PRIVATE-CANARY";
    let padding = "x".repeat(4096 - credential_prefix.len());
    let shim = format!(
        "#!/bin/sh\nprintf '%s' '{padding}' >&2\nprintf 'https://user:PRIVATE-CANARY@example.invalid\\n' >&2\nexit 23\n"
    );
    write_executable_shim(&bin.join("docker"), &shim);
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(archive_image_and_removal_failures_redact_before_the_diagnostic_cut)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let assert_redacted = |message: String, command: &str, target: &str| {
        assert!(message.contains(command), "{message}");
        assert!(message.contains(target), "{message}");
        assert!(!message.contains("PRIVATE-CANARY"), "{message}");
        assert!(message.contains("<redacted>@example.invalid"), "{message}");
    };
    assert_redacted(
        runtime
            .copy_archive_bounded("archive-cut-fixture", "reward.json", Duration::from_secs(5))
            .map(|_| ())
            .unwrap_err()
            .to_string(),
        "docker cp",
        "archive-cut-fixture",
    );
    let mut archive = runtime
        .copy_archive("streamed-archive-cut-fixture", "reward.json")
        .unwrap();
    assert_redacted(
        std::io::Read::read_to_end(&mut archive, &mut Vec::new())
            .unwrap_err()
            .to_string(),
        "docker cp",
        "streamed-archive-cut-fixture",
    );
    assert_redacted(
        runtime
            .remove(
                &DockerRemoveRequest::owned_image_tag("aiperf-eval:cut-fixture", "trial-fixture")
                    .with_deadline(Duration::from_secs(5)),
            )
            .unwrap_err()
            .to_string(),
        "docker image",
        "aiperf-eval:cut-fixture",
    );
    assert_redacted(
        runtime
            .remove(
                &DockerRemoveRequest::new(["container", "rm", "removal-cut-fixture"])
                    .with_deadline(Duration::from_secs(5)),
            )
            .unwrap_err()
            .to_string(),
        "docker remove",
        "removal-cut-fixture",
    );
}

#[test]
fn archive_and_owned_image_absence_still_match_the_raw_daemon_response() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\ncase \"$1\" in\n  cp) printf 'Error response from daemon: Could not find the file reward.json in container archive-absent-fixture\\n' >&2 ;;\n  image) printf 'Error response from daemon: No such image: aiperf-eval:absent-fixture\\n' >&2 ;;\nesac\nexit 1\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(archive_and_owned_image_absence_still_match_the_raw_daemon_response)
        ),
        &[("PATH", Some(child_path.as_str()))],
    ) {
        return;
    }

    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let missing = runtime
        .copy_archive_bounded(
            "archive-absent-fixture",
            "reward.json",
            Duration::from_secs(5),
        )
        .map(|_| ())
        .unwrap_err();
    assert_eq!(
        missing,
        EvalExecutionError::ArtifactNotFound("reward.json".to_owned())
    );
    runtime
        .remove(
            &DockerRemoveRequest::owned_image_tag("aiperf-eval:absent-fixture", "trial-fixture")
                .with_deadline(Duration::from_secs(5)),
        )
        .expect("an exactly absent owned tag is already cleaned up");
}

#[test]
fn label_sweep_timeout_is_labelled_cleanup() {
    let error = docker_container_ids_by_label(
        RealClock::new(),
        "aiperf.agent.environment.run=fixture",
        Duration::ZERO,
    )
    .expect_err("an exhausted teardown deadline must time out");
    assert!(matches!(
        error,
        EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::Cleanup,
            ..
        }
    ));
    assert!(error.to_string().contains("cleanup"), "{error}");
}

#[test]
fn compose_owned_resources_use_full_ids_and_volume_names_for_removal() {
    let temporary = tempfile::tempdir().unwrap();
    let bin = temporary.path().join("bin");
    fs::create_dir(&bin).unwrap();
    write_executable_shim(
        &bin.join("docker"),
        "#!/bin/sh\nprintf '%s\\n' \"$@\" >> \"$AIPERF_TEST_SHIM_LOG\"\ncase \"$1\" in\n  container|network)\n    case \" $* \" in *' --no-trunc '*) ;; *) exit 98 ;; esac\n    if [ \"$1\" = network ] && [ -f \"$AIPERF_TEST_SHIM_SHORT\" ]; then printf 'bbbbbbbbbbbb\\n'; exit 0; fi\n    printf 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\\n'\n    ;;\n  volume)\n    case \" $* \" in *' --no-trunc '*) printf 'unknown flag: --no-trunc\\n' >&2; exit 125 ;; esac\n    if [ -f \"$AIPERF_TEST_SHIM_BAD_VOLUME\" ]; then printf '../outside-project\\n'; exit 0; fi\n    printf 'compose-owned-ids-fixture_cache\\n'\n    ;;\n  *) exit 97 ;;\nesac\n",
    );
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let child_path = format!("{}:{}", bin.display(), inherited.to_string_lossy());
    let log = temporary.path().join("listing");
    let short = temporary.path().join("short-network");
    let bad_volume = temporary.path().join("bad-volume");
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(compose_owned_resources_use_full_ids_and_volume_names_for_removal)
        ),
        &[
            ("PATH", Some(child_path.as_str())),
            ("AIPERF_TEST_SHIM_LOG", log.to_str()),
            ("AIPERF_TEST_SHIM_SHORT", short.to_str()),
            ("AIPERF_TEST_SHIM_BAD_VOLUME", bad_volume.to_str()),
        ],
    ) {
        return;
    }
    let log = std::path::PathBuf::from(std::env::var_os("AIPERF_TEST_SHIM_LOG").unwrap());
    let short = std::path::PathBuf::from(std::env::var_os("AIPERF_TEST_SHIM_SHORT").unwrap());
    let bad_volume =
        std::path::PathBuf::from(std::env::var_os("AIPERF_TEST_SHIM_BAD_VOLUME").unwrap());

    let project = ComposeProjectId::new("compose-owned-ids-fixture").unwrap();
    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let compose = runtime.compose_runtime().unwrap();
    let resources = compose
        .compose_owned_resources(
            &project,
            EvalExecutionPhase::Cleanup,
            Duration::from_secs(5),
        )
        .unwrap();
    let expected_id = "a".repeat(64);
    let expected_volume = "compose-owned-ids-fixture_cache".to_owned();
    assert_eq!(resources.containers(), std::slice::from_ref(&expected_id));
    assert_eq!(resources.networks(), std::slice::from_ref(&expected_id));
    assert_eq!(
        resources.volumes(),
        std::slice::from_ref(&expected_volume),
        "the volume removal list must carry the Docker volume NAME, not a 64-hex ID"
    );
    let arguments = fs::read_to_string(log).unwrap();
    assert_eq!(
        arguments.matches("--no-trunc").count(),
        2,
        "only container and network listings support --no-trunc: {arguments}"
    );

    fs::write(&short, "").unwrap();
    let error = compose
        .compose_owned_resources(
            &project,
            EvalExecutionPhase::Cleanup,
            Duration::from_secs(5),
        )
        .expect_err("a truncated network ID must refuse the whole discovery");
    assert!(matches!(
        error,
        EvalExecutionError::ProcessFailure(message)
            if message.contains("malformed full resource identifier")
    ));

    fs::remove_file(&short).unwrap();
    fs::write(bad_volume, "").unwrap();
    let error = compose
        .compose_owned_resources(
            &project,
            EvalExecutionPhase::Cleanup,
            Duration::from_secs(5),
        )
        .expect_err("an unsafe volume name must refuse the whole discovery");
    assert!(matches!(
        error,
        EvalExecutionError::ProcessFailure(message)
            if message.contains("malformed volume name")
    ));
}

#[test]
#[ignore = "requires Docker, static command authority and alpine:3.20"]
fn compose_health_probe_admits_the_discovered_full_container_id() {
    use crate::execution::contracts::execution::DockerComposeExecRequest;
    use crate::model::wire::plan::ComposeServiceName;

    assert!(command_authority_available());
    let temporary = tempfile::tempdir().unwrap();
    let name = format!("aiperf-compose-id-{}", uuid::Uuid::new_v4().simple());
    let project = ComposeProjectId::new(&name).unwrap();
    let mut arguments = vec![
        "create".to_owned(),
        "--name".to_owned(),
        name.clone(),
        "--network".to_owned(),
        "none".to_owned(),
        "--init".to_owned(),
    ];
    for (key, value) in project.ownership_labels().into_iter().chain([
        ("com.docker.compose.project".to_owned(), name.clone()),
        ("com.docker.compose.service".to_owned(), "main".to_owned()),
    ]) {
        arguments.extend(["--label".to_owned(), format!("{key}={value}")]);
    }
    append_authority_mounts(&mut arguments, temporary.path(), None).unwrap();
    arguments.extend([
        "alpine:3.20".to_owned(),
        "sleep".to_owned(),
        "infinity".to_owned(),
    ]);
    struct Cleanup(String);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = Command::new("docker")
                .args(["rm", "--force", &self.0])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        }
    }
    let _cleanup = Cleanup(name.clone());
    let created = Command::new("docker").args(arguments).output().unwrap();
    assert!(
        created.status.success(),
        "{}",
        String::from_utf8_lossy(&created.stderr)
    );
    let started = Command::new("docker")
        .args(["start", &name])
        .output()
        .unwrap();
    assert!(
        started.status.success(),
        "{}",
        String::from_utf8_lossy(&started.stderr)
    );
    let runtime = DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let compose = runtime.compose_runtime().unwrap();
    for (command, succeeds) in [("true", true), ("false", false)] {
        let result = compose.compose_exec(
            &DockerComposeExecRequest::new(
                project.clone(),
                ComposeServiceName::main(),
                ["/bin/sh", "-c", command],
                BTreeMap::new(),
                BTreeMap::new(),
            )
            .with_phase(
                EvalExecutionPhase::Healthcheck,
                None,
                None,
                Some(Duration::from_secs(10)),
            ),
        );
        if succeeds {
            result.expect("full-id Compose lookup must pass real daemon authority admission");
        } else {
            assert!(
                matches!(result, Err(EvalExecutionError::ProcessFailure(_))),
                "{result:?}"
            );
        }
    }
    let removed = Command::new("docker")
        .args(["rm", "--force", &name])
        .output()
        .unwrap();
    assert!(
        removed.status.success(),
        "explicit named-container cleanup failed: {}",
        String::from_utf8_lossy(&removed.stderr)
    );
    let inspected = Command::new("docker")
        .args(["container", "inspect", &name])
        .output()
        .unwrap();
    assert!(
        !inspected.status.success(),
        "named container {name} still exists after explicit cleanup"
    );
}
