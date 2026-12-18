// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[cfg(unix)]
#[test]
fn verifier_launcher_handles_canary_prefixed_bash_and_sh_only_scripts() {
    let root = tempfile::tempdir().unwrap();
    let script = root.path().join("test.sh");
    for (path, body) in [
        (
            "/usr/bin:/bin",
            "# synthetic canary\n\n#!/bin/bash\nset -uo pipefail\nvalues=(scored)\nprintf '%s' \"${values[0]}\"\n",
        ),
        (
            root.path().to_str().unwrap(),
            "#!/bin/sh\nset -eu\nprintf scored\n",
        ),
    ] {
        // Publish outside this forking test process: an inherited writable
        // descriptor, not an unreaped prior iteration, can make exec text-busy.
        super::write_executable_shim(&script, body);
        let mut command = super::verifier_command();
        command[3] = script.to_str().unwrap().to_owned();
        let output = Command::new(&command[0])
            .args(&command[1..])
            .env("PATH", path)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, b"scored");
    }
}

#[cfg(unix)]
#[test]
fn verifier_launcher_honors_real_shebang_and_preserves_exit_status() {
    let root = tempfile::tempdir().unwrap();
    let script = root.path().join("test.sh");
    for (body, status, stdout) in [
        ("#!/bin/echo shebang-selected\nexit 37\n", 0, true),
        ("# no usable shebang\nexit 37\n", 37, false),
    ] {
        super::write_executable_shim(&script, body);
        let mut command = super::verifier_command();
        command[3] = script.to_str().unwrap().to_owned();
        let output = Command::new(&command[0])
            .args(&command[1..])
            .env("PATH", "/usr/bin:/bin")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(status), "{output:?}");
        assert_eq!(output.stdout.starts_with(b"shebang-selected"), stdout);
    }
}

#[test]
fn verifier_runtime_preserves_nonzero_status_and_only_scores_valid_written_reward() {
    struct Runtime {
        json: Option<&'static [u8]>,
        text: Option<&'static [u8]>,
        failure: bool,
        archive_failure: bool,
    }

    impl DockerRuntime for Runtime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }
        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("verifier fixture does not build")
        }
        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("verifier fixture does not create")
        }
        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("verifier fixture does not start")
        }
        fn exec(&self, _: &super::DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("verifier uses status-preserving execution")
        }
        fn exec_verifier(&self, _: &super::DockerExecRequest) -> Result<i32, EvalExecutionError> {
            if self.failure {
                Err(EvalExecutionError::ProcessFailure(
                    "daemon failure".to_owned(),
                ))
            } else {
                Ok(1)
            }
        }
        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            panic!("verifier fixture does not copy")
        }
        fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
            if self.archive_failure && source.ends_with("reward.txt") {
                return Err(EvalExecutionError::ProcessFailure(
                    "docker cp provider failure".to_owned(),
                ));
            }
            let body = if source.ends_with("reward.json") {
                self.json
            } else {
                self.text
            }
            .ok_or_else(|| EvalExecutionError::ArtifactNotFound(source.to_owned()))?;
            let name = std::path::Path::new(source).file_name().unwrap();
            let mut archive = tar::Builder::new(Vec::new());
            let mut header = tar::Header::new_gnu();
            header.set_size(body.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            archive.append_data(&mut header, name, body).unwrap();
            Ok(Box::new(io::Cursor::new(archive.into_inner().unwrap())))
        }
        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("verifier fixture does not remove")
        }
    }

    let workspace = tempfile::tempdir().unwrap();
    let request = super::DockerExecRequest::new(
        "verifier",
        super::verifier_command(),
        Default::default(),
        Default::default(),
    );
    for (json, text, expected) in [
        (None, Some(b"0".as_slice()), 0.0),
        (Some(b"{\"reward\":0.25}".as_slice()), None, 0.25),
    ] {
        let runtime = Runtime {
            json,
            text,
            failure: false,
            archive_failure: false,
        };
        let exit_status = runtime.exec_verifier(&request).unwrap();
        let reward =
            read_reward_with_runtime(&runtime, "verifier", &workspace, None, exit_status).unwrap();
        assert_eq!(reward.metrics["reward"], expected);
    }
    let runtime = Runtime {
        json: None,
        text: None,
        failure: false,
        archive_failure: false,
    };
    let exit_status = runtime.exec_verifier(&request).unwrap();
    let error = read_reward_with_runtime(&runtime, "verifier", &workspace, None, exit_status)
        .expect_err("missing reward cannot score");
    assert!(matches!(
        error,
        EvalExecutionError::ClassifiedTrial(ref failure)
            if failure.cause() == crate::model::report::vocabulary::CauseCode::VerifierFailed
    ));
    let runtime = Runtime {
        json: Some(b"{\"reward\":0}"),
        text: None,
        failure: false,
        archive_failure: true,
    };
    let reward = read_reward_with_runtime(&runtime, "verifier", &workspace, None, 1)
        .expect("valid JSON takes precedence over an unreadable unused text fallback");
    assert_eq!(reward.metrics["reward"], 0.0);
    let runtime = Runtime {
        json: None,
        text: Some(b"0"),
        failure: false,
        archive_failure: true,
    };
    let error = read_reward_with_runtime(&runtime, "verifier", &workspace, None, 1)
        .expect_err("an unreadable selected text fallback cannot score");
    assert!(matches!(
        &error,
        EvalExecutionError::VerifierProcessFailure {
            stage: "reward archive"
        }
    ));
    assert_eq!(
        error.classified_trial_cause(),
        Some(CauseCode::VerifierFailed)
    );
    assert!(!error.to_string().contains("docker cp provider failure"));
    let runtime = Runtime {
        json: Some(b"{malformed json}"),
        text: Some(b"0"),
        failure: false,
        archive_failure: false,
    };
    let error = read_reward_with_runtime(&runtime, "verifier", &workspace, None, 1)
        .expect_err("malformed present JSON cannot use the text fallback");
    assert_eq!(
        error.classified_trial_cause(),
        Some(CauseCode::VerifierFailed)
    );
    let runtime = Runtime {
        json: None,
        text: Some(b"0"),
        failure: true,
        archive_failure: false,
    };
    assert!(matches!(
        runtime.exec_verifier(&request),
        Err(EvalExecutionError::ProcessFailure(message)) if message == "daemon failure"
    ));
}

#[test]
fn malformed_verifier_reward_is_typed_without_exposing_authored_bytes() {
    let failure = super::parse_reward(Some(b"{secret=private-value, invalid JSON}"), None, None, 0)
        .expect_err("malformed verifier reward cannot score");
    assert_eq!(
        failure.classified_trial_cause(),
        Some(crate::model::report::vocabulary::CauseCode::VerifierFailed)
    );
    assert!(!failure.to_string().contains("private-value"));
}

#[test]
fn invalid_provider_verifier_status_cannot_score_a_written_reward() {
    for status in [0, 1, 255] {
        assert_eq!(
            super::validated_verifier_exit_status(status).unwrap(),
            status
        );
    }
    for status in [-2, -1, 256] {
        assert!(matches!(
            super::validated_verifier_exit_status(status),
            Err(EvalExecutionError::ClassifiedTrial(ref failure))
                if failure.cause() == crate::model::report::vocabulary::CauseCode::VerifierFailed
        ));
        assert!(matches!(
            super::parse_reward(None, Some(b"0"), None, status),
            Err(EvalExecutionError::ClassifiedTrial(ref failure))
                if failure.cause() == crate::model::report::vocabulary::CauseCode::VerifierFailed
        ));
    }
}

#[test]
fn standard_reward_collection_reads_the_bounded_archive_without_host_copy() {
    struct ArchiveRuntime;

    impl DockerRuntime for ArchiveRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not build")
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not create")
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not start")
        }

        fn exec(&self, _: &super::DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not execute")
        }

        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            panic!("standard verifier rewards must not be copied onto the host")
        }

        fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
            let name = std::path::Path::new(source)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            let mut archive = tar::Builder::new(Vec::new());
            let body = if name == "reward.json" {
                b"{\"reward\":1}".as_slice()
            } else {
                b"".as_slice()
            };
            let mut header = tar::Header::new_gnu();
            header.set_size(body.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            archive.append_data(&mut header, name, body).unwrap();
            Ok(Box::new(io::Cursor::new(archive.into_inner().unwrap())))
        }

        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not remove")
        }
    }

    let workspace = tempfile::tempdir().unwrap();
    let reward = read_reward_with_runtime(&ArchiveRuntime, "verifier", &workspace, None, 0)
        .expect("standard verifier rewards must use the bounded archive path");

    assert_eq!(reward.metrics.get("reward"), Some(&1.0));
}

#[test]
fn standard_reward_collection_uses_a_bounded_archive_without_an_authored_timeout() {
    struct BoundedArchiveRuntime;

    impl DockerRuntime for BoundedArchiveRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not build")
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not create")
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not start")
        }

        fn exec(&self, _: &super::DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not execute")
        }

        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not copy")
        }

        fn copy_archive(&self, _: &str, _: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
            panic!("standard verifier rewards must use a bounded archive")
        }

        fn copy_archive_bounded(
            &self,
            _: &str,
            source: &str,
            deadline: Duration,
        ) -> Result<Box<dyn Read>, EvalExecutionError> {
            assert_eq!(deadline, Duration::from_secs(10));
            if source.ends_with("reward.txt") {
                return Err(EvalExecutionError::ArtifactNotFound(
                    "reward.txt".to_owned(),
                ));
            }
            let mut archive = tar::Builder::new(Vec::new());
            let body = b"{\"reward\":1}";
            let mut header = tar::Header::new_gnu();
            header.set_size(body.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            archive
                .append_data(&mut header, "reward.json", body.as_slice())
                .unwrap();
            Ok(Box::new(io::Cursor::new(archive.into_inner().unwrap())))
        }

        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not remove")
        }
    }

    let workspace = tempfile::tempdir().unwrap();
    let reward = read_reward_with_runtime(&BoundedArchiveRuntime, "verifier", &workspace, None, 0)
        .expect("an absent optional reward.txt must not reject reward.json");

    assert_eq!(reward.metrics.get("reward"), Some(&1.0));
}
