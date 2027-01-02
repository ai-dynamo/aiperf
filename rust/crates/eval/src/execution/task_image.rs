// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Task-image build and pull helpers generic over the injected
//! [`DockerRuntime`] trait.
//!
//! These are provider-neutral: they issue trait requests and freeze the
//! returned identity, and never construct a Docker CLI runtime. The concrete
//! provider (`aiperf-eval-docker`) and the bound task image
//! ([`crate::execution::task::image`]) both call them.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::execution::contracts::execution::{
    DockerBuildRequest, DockerRuntime, DockerUnverifiedNativeBinding, freeze_docker_image_identity,
};
use crate::model::report::vocabulary::CauseCode;
use crate::model::wire::execution_error::{ClassifiedTrialFailure, EvalExecutionError};
use crate::source::import::HarborTaskPackage;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

/// Byte cap for the retained task-private build diagnostic: the same 4 KiB
/// tail bound the build pump applies, so classification never widens the
/// channel the capture established.
const TASK_PRIVATE_BUILD_DIAGNOSTIC_CAP: usize = 4096;

/// Bounds and redacts a build failure's provider diagnostic for the
/// task-private channel. The CLI runtime already redacts and tail-bounds its
/// own capture; this seam re-applies both because `build_image_id` is a
/// provider trait whose other implementations supply arbitrary text. Returns
/// `None` for an empty diagnostic so no content-free artifact is persisted.
fn task_private_build_diagnostic(detail: &str) -> Option<String> {
    const TRUNCATED: &str = "<truncated>\n";
    let redacted = aiperf_core::model::exchange::redact::redact_error_detail(detail);
    let trimmed = redacted.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= TASK_PRIVATE_BUILD_DIAGNOSTIC_CAP {
        return Some(trimmed.to_owned());
    }
    // Redaction precedes truncation; keep the tail (the builder's failure
    // summary ends the stream) on a char boundary with the marker's bytes
    // reserved.
    let mut tail = trimmed.len() - (TASK_PRIVATE_BUILD_DIAGNOSTIC_CAP - TRUNCATED.len());
    while !trimmed.is_char_boundary(tail) {
        tail += 1;
    }
    Some(format!("{TRUNCATED}{}", &trimmed[tail..]))
}

/// Classifies a failed image build as an environment-build failure while
/// retaining its bounded redacted diagnostic.
pub fn classify_docker_build_failure(error: EvalExecutionError) -> EvalExecutionError {
    match error {
        // The Docker build command exited unsuccessfully before any agent action. A missing
        // Docker executable, unsupported capability, or preflight failure is not a task build.
        // The public reason stays content-free (it reaches the shared log and
        // record); the bounded redacted diagnostic rides the typed failure as
        // task-private evidence for the trial layer to persist — discarding
        // it here leaves a failed build with no diagnosable record anywhere.
        EvalExecutionError::ProcessFailure(detail) => {
            let failure = ClassifiedTrialFailure::new(
                CauseCode::EnvironmentBuildFailed,
                "Docker task environment build failed",
            );
            EvalExecutionError::ClassifiedTrial(match task_private_build_diagnostic(&detail) {
                Some(diagnostic) => failure.with_task_private_diagnostic(diagnostic),
                None => failure,
            })
        }
        error => error,
    }
}

/// Resolve an authored prebuilt selector, pulling only after confirmed absence.
/// The returned binding freezes the local ID; no external selector is owned for cleanup.
pub fn prepare_prebuilt_task_image(
    runtime: &dyn DockerRuntime,
    reference: &str,
    source_digest: &ArtifactDigest,
) -> Result<DockerUnverifiedNativeBinding, EvalExecutionError> {
    let inspection = Duration::from_secs(30);
    let identity = match runtime.lookup_local_image(reference, inspection)? {
        Some(identity) => identity,
        None => {
            runtime.pull_image_bounded(reference, Duration::from_secs(30 * 60))?;
            runtime.inspect_local_image(reference, inspection)?
        }
    };
    if identity.os() != "linux" {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "Linux prebuilt task image",
        ));
    }
    DockerUnverifiedNativeBinding::prebuilt(reference, source_digest, identity)
}

/// `deadline` is the environment build budget the caller honors — the Harbor
/// task flows pass the authored `[environment].build_timeout_sec` or Harbor's
/// default ([`HarborTaskPackage::DEFAULT_ENVIRONMENT_BUILD_TIMEOUT`]); `None`
/// leaves the request without a deadline, which the CLI runtime bounds by the
/// same Harbor default as a backstop.
pub fn build_bound_task_image(
    runtime: &dyn DockerRuntime,
    environment_root: &Path,
    tag: &str,
    build_network: &str,
    source_digest: &ArtifactDigest,
    deadline: Option<Duration>,
) -> Result<DockerUnverifiedNativeBinding, EvalExecutionError> {
    let (os, architecture) = runtime.build_platform()?;
    build_bound_task_image_for(
        runtime,
        environment_root,
        tag,
        build_network,
        source_digest,
        &os,
        &architecture,
        deadline,
    )
}

/// [`build_bound_task_image`] for an explicit `os/architecture`: an image the
/// daemon runs under emulation is built and frozen for its own platform, not
/// labelled with the daemon's native one.
#[allow(clippy::too_many_arguments)]
pub fn build_bound_task_image_for(
    runtime: &dyn DockerRuntime,
    environment_root: &Path,
    tag: &str,
    build_network: &str,
    source_digest: &ArtifactDigest,
    os: &str,
    architecture: &str,
    deadline: Option<Duration>,
) -> Result<DockerUnverifiedNativeBinding, EvalExecutionError> {
    let build = DockerBuildRequest::new([
        "build",
        "--network",
        build_network,
        "--label",
        &format!("aiperf.eval.trial={tag}"),
        "--tag",
        tag,
        environment_root.to_string_lossy().as_ref(),
    ])
    .with_network_lease(build_network);
    let build = match deadline {
        Some(deadline) => build.with_deadline(deadline),
        None => build,
    };
    freeze_docker_image_identity(runtime, &build, tag, source_digest, os, architecture)
        .map_err(classify_docker_build_failure)
}

/// Resolves a standard task directory's source and `environment/` roots.
pub fn standard_task_roots<'a>(
    package: &HarborTaskPackage,
    source_root: &'a Path,
) -> Result<(&'a Path, PathBuf), EvalExecutionError> {
    if !package.is_standard_directory() {
        return Err(EvalExecutionError::Materialization(
            "Docker execution requires a standard task directory".to_owned(),
        ));
    }
    let environment_root = source_root.join("environment");
    if package
        .execution_plan()
        .environment()
        .image_source
        .reference()
        .is_none()
        && !environment_root.join("Dockerfile").is_file()
    {
        return Err(EvalExecutionError::Materialization(
            "standard task is missing environment/Dockerfile".to_owned(),
        ));
    }
    Ok((source_root, environment_root))
}
