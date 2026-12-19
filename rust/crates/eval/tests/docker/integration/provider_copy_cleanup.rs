// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual bounded provider copy and exact absent-image cleanup proofs.

#[cfg(unix)]
use crate::docker_integration::process_fixture::write_executable_shim;
use crate::execution::contracts::execution::{DockerRemoveRequest, DockerRuntime};
#[cfg(unix)]
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::execution_error::EvalExecutionPhase;
use aiperf_eval::docker::{
    DockerCliRuntime,
    process_probe::{docker_output_stream_bounded, is_exact_missing_image_diagnostic},
};
use std::time::Duration;

const MAX_DOCKER_COMMAND_OUTPUT_BYTES: usize = 1024 * 1024;

#[test]
#[ignore = "requires a Docker daemon"]
fn docker_cli_missing_owned_image_tag_is_idempotent() {
    let tag = format!("aiperf-eval:missing-{}", uuid::Uuid::new_v4().simple());
    let clock = aiperf_core::clock::RealClock::new();
    let runtime = DockerCliRuntime::agent_environment_runtime(clock.clone());
    let mut output = Vec::new();
    let (status, diagnostic) = docker_output_stream_bounded(
        clock,
        &[
            "image".to_owned(),
            "inspect".to_owned(),
            tag.clone(),
            "--format".to_owned(),
            r#"{{ index .Config.Labels "aiperf.eval.trial" }}"#.to_owned(),
        ],
        &tag,
        EvalExecutionPhase::CollectionHook,
        Duration::from_secs(5),
        &mut output,
        MAX_DOCKER_COMMAND_OUTPUT_BYTES,
        "docker",
        None,
    )
    .expect("bounded Docker image inspection");
    assert!(
        !status.success() && is_exact_missing_image_diagnostic(&diagnostic, &tag, &output),
        "unexpected image absence: status={status}, output={output:?}, diagnostic={diagnostic:?}"
    );
    runtime
        .remove(
            &DockerRemoveRequest::owned_image_tag(&tag, &tag).with_deadline(Duration::from_secs(5)),
        )
        .expect("an exact absent tag is already cleaned up");
}

#[cfg(unix)]
#[test]
fn bounded_provider_copy_exposes_content_size_without_classifying_other_archives() {
    let temporary = tempfile::tempdir().expect("create bounded provider shim root");
    let shim = temporary.path().join("docker-shim");
    write_executable_shim(&shim, "#!/bin/sh\nprintf oversized-output\n");
    let error = docker_output_stream_bounded(
        aiperf_core::clock::RealClock::new(),
        &[
            "cp".to_owned(),
            "container:/declared-artifact".to_owned(),
            "-".to_owned(),
        ],
        "container",
        EvalExecutionPhase::CollectionHook,
        Duration::from_secs(5),
        &mut Vec::new(),
        4,
        shim.to_str().expect("UTF-8 shim path"),
        None,
    )
    .expect_err("oversize content must retain a typed but unclassified limit error");
    assert_eq!(error, EvalExecutionError::BoundedOutputTooLarge);
    assert_eq!(error.classified_trial_cause(), None);
}
