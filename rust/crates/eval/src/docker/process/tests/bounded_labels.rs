// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use crate::execution::contracts::adapter_supervision::AdapterSupervisionError;

use super::*;

#[test]
fn image_lookup_distinguishes_absence_from_provider_failures() {
    use super::super::cli_runtime::decode_image_lookup;

    let image = "registry.example/task:latest";
    let missing = format!("Error response from daemon: No such image: {image}\n");
    assert_eq!(
        decode_image_lookup(false, missing.as_bytes(), image, b"[]\n").unwrap(),
        None
    );
    for diagnostic in [
        b"Cannot connect to the Docker daemon\n".as_slice(),
        b"authorization denied\n".as_slice(),
        b"Error response from daemon: No such image: another:tag\n".as_slice(),
    ] {
        assert!(decode_image_lookup(false, diagnostic, image, b"[]\n").is_err());
    }
    assert!(decode_image_lookup(true, b"", image, b"[]\n").is_err());
    let output = format!(
        r#"{{"Id":"sha256:{}","Os":"linux","Architecture":"amd64"}}"#,
        "a".repeat(64),
    );
    let identity = decode_image_lookup(true, b"", image, output.as_bytes())
        .unwrap()
        .unwrap();
    assert_eq!(identity.image_id(), format!("sha256:{}", "a".repeat(64)));
}

#[test]
fn image_lookup_and_pull_refuse_options_and_exhausted_deadlines() {
    let runtime = DockerCliRuntime::agent_environment_runtime(
        crate::docker::frozen_clock::FrozenClock::new(),
    );
    for image in ["", "--all-tags", "bad\nselector", "bad selector"] {
        assert_eq!(
            runtime.inspect_local_image(image, Duration::from_secs(10)),
            Err(EvalExecutionError::InvalidRecipe("Docker image selector")),
        );
        assert!(runtime.lookup_local_image(image, Duration::ZERO).is_err());
        assert!(runtime.pull_image_bounded(image, Duration::ZERO).is_err());
    }
    assert!(
        runtime
            .lookup_local_image("fixture:latest", Duration::ZERO)
            .is_err()
    );
    assert!(
        runtime
            .pull_image_bounded("fixture:latest", Duration::ZERO)
            .is_err()
    );
}

#[cfg(unix)]
#[test]
fn inspect_fixed_json_stdin_with_an_exhausted_deadline_wears_the_timeout_label() {
    let runtime = DockerCliRuntime::agent_environment_runtime(
        crate::docker::frozen_clock::FrozenClock::new(),
    );
    let stdin = tempfile::NamedTempFile::new().expect("fixture stdin file");
    let error = runtime
        .inspect_fixed_json_stdin(
            &["cp".to_owned(), "-".to_owned(), "fixture:/".to_owned()],
            stdin.reopen().expect("fixture stdin reopens"),
            Duration::ZERO,
            1024,
            bounded_docker_labels!("fixture bounded installation"),
        )
        .expect_err("an exhausted deadline refuses the bounded call");
    assert_eq!(
        error,
        EvalExecutionError::UnsupportedEnforcement("fixture bounded installation timed out")
    );
}

#[test]
fn local_image_inspection_with_an_exhausted_deadline_wears_the_timeout_label() {
    // The image-binding seams forward this boundary's class label to the
    // user, so the production label text is pinned here. The zero deadline
    // short-circuits before any spawn: this never touches a Docker daemon.
    let runtime = DockerCliRuntime::agent_environment_runtime(
        crate::docker::frozen_clock::FrozenClock::new(),
    );
    let error = runtime
        .inspect_local_image("aiperf-eval:fixture", Duration::ZERO)
        .expect_err("an exhausted deadline refuses the bounded inspection");
    assert_eq!(
        error,
        EvalExecutionError::UnsupportedEnforcement("Docker image identity inspection timed out")
    );
}

#[test]
fn started_image_inspection_with_an_exhausted_deadline_wears_the_timeout_label() {
    // Same pin for the started-container boundary whose only production
    // consumer is the image-binding verification seam.
    let runtime = DockerCliRuntime::agent_environment_runtime(
        crate::docker::frozen_clock::FrozenClock::new(),
    );
    let error = runtime
        .inspect_started_image("fixture-container", Duration::ZERO)
        .expect_err("an exhausted deadline refuses the bounded inspection");
    assert_eq!(
        error,
        EvalExecutionError::UnsupportedEnforcement(
            "started Docker container image inspection timed out"
        )
    );
}

#[test]
fn driver_spawn_identity_failure_keeps_the_failure_class_label() {
    // A bounded-call failure must keep its own class label through this seam
    // rather than flattening to "capture Driver spawn refused", which would
    // make a startup timeout read as a refusal.
    assert!(matches!(
        super::driver_identity_failure(EvalExecutionError::UnsupportedEnforcement(
            "capture Driver spawn identity timed out"
        )),
        AdapterSupervisionError::Process(message)
            if message == "capture Driver spawn identity timed out"
    ));
    assert!(matches!(
        super::driver_identity_failure(EvalExecutionError::UnsupportedEnforcement(
            "capture Driver spawn identity exited nonzero"
        )),
        AdapterSupervisionError::Process(message)
            if message == "capture Driver spawn identity exited nonzero"
    ));
    // Anything but the bounded call's refusal variant keeps the
    // unqualified boundary label.
    assert!(matches!(
        super::driver_identity_failure(EvalExecutionError::RuntimeContext("fixture")),
        AdapterSupervisionError::Process(message)
            if message == "capture Driver spawn identity"
    ));
}
