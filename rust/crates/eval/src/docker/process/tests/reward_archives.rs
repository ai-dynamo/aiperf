// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::model::wire::plan::ComposeServiceName;

#[test]
fn reward_archive_rejects_a_verifier_authored_symlink() {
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
            panic!("reward archive test does not copy")
        }

        fn copy_archive(&self, _: &str, _: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
            let mut archive = tar::Builder::new(Vec::new());
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Symlink);
            header.set_size(0);
            archive
                .append_link(&mut header, "reward.json", "/verifier-controlled")
                .unwrap();
            Ok(Box::new(io::Cursor::new(archive.into_inner().unwrap())))
        }

        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("reward archive test does not remove")
        }
    }

    let error = read_optional_reward_archive(
        &ArchiveRuntime,
        "verifier",
        "/logs/verifier/reward.json",
        None,
    )
    .expect_err("reward symlinks must never be followed from a reward archive");

    assert!(
        matches!(
            error,
            EvalExecutionError::VerifierProcessFailure {
                stage: "reward archive evidence"
            }
        ),
        "unexpected error: {error:?}"
    );
}

#[test]
fn compose_reward_archive_rejects_a_matching_symlink_instead_of_falling_back() {
    let mut archive = tar::Builder::new(Vec::new());
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Symlink);
    header.set_size(0);
    archive
        .append_link(&mut header, "reward.json", "/verifier-controlled")
        .unwrap();
    let archive = Box::new(io::Cursor::new(archive.into_inner().unwrap()));
    let error = super::read_optional_service_archive(archive, "/logs/verifier/reward.json", None)
        .expect_err("a matching symlink is an unsafe reward, not an absent JSON file");
    assert!(matches!(
        error,
        EvalExecutionError::ArtifactCollection(message) if message.contains("regular file")
    ));
}

#[test]
fn reward_archives_without_the_requested_file_cannot_authorize_text_fallback() {
    struct WrongArchiveRuntime {
        malformed: bool,
        pre_reader_error: Option<EvalExecutionError>,
    }

    impl DockerRuntime for WrongArchiveRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }
        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn exec(&self, _: &super::DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
            if let Some(error) = &self.pre_reader_error {
                return Err(error.clone());
            }
            if self.malformed {
                return Ok(Box::new(io::Cursor::new(vec![0xff; 512])));
            }
            let name = if source.ends_with("reward.txt") {
                "reward.txt"
            } else {
                "other/reward.json"
            };
            Ok(Box::new(io::Cursor::new(reward_archive(name))))
        }
        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
    }

    fn reward_archive(name: &str) -> Vec<u8> {
        reward_archive_with_body(name, b"0")
    }

    fn reward_archive_with_body(name: &str, body: &[u8]) -> Vec<u8> {
        let mut archive = tar::Builder::new(Vec::new());
        let mut header = tar::Header::new_gnu();
        header.set_size(body.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        archive.append_data(&mut header, name, body).unwrap();
        archive.into_inner().unwrap()
    }

    let workspace = tempfile::tempdir().unwrap();
    for malformed in [false, true] {
        let error = read_reward_with_runtime(
            &WrongArchiveRuntime {
                malformed,
                pre_reader_error: None,
            },
            "verifier",
            &workspace,
            None,
            1,
        )
        .expect_err("untrusted JSON archive cannot fall back to a text reward");
        assert!(matches!(
            error,
            EvalExecutionError::VerifierProcessFailure {
                stage: "reward archive evidence"
            }
        ));
        assert_eq!(
            error.classified_trial_cause(),
            Some(CauseCode::VerifierFailed)
        );
    }
    for (source_error, expected_cause) in [
        (
            EvalExecutionError::BoundedOutputTooLarge,
            Some(CauseCode::VerifierFailed),
        ),
        (
            EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::CollectionHook,
                timeout: Duration::from_secs(1),
            },
            Some(CauseCode::VerifierFailed),
        ),
        (
            EvalExecutionError::ArtifactCollection("host archive write failed".to_owned()),
            None,
        ),
    ] {
        let error = read_reward_with_runtime(
            &WrongArchiveRuntime {
                malformed: false,
                pre_reader_error: Some(source_error),
            },
            "verifier",
            &workspace,
            None,
            1,
        )
        .expect_err("pre-reader failure must not authorize a fallback");
        assert_eq!(error.classified_trial_cause(), expected_cause);
    }
    assert_eq!(
        EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::CollectionHook,
            timeout: Duration::from_secs(1),
        }
        .classified_trial_cause(),
        None,
        "the same timeout outside selected reward collection is not a verifier failure"
    );

    struct WrongArchiveLease {
        main: crate::model::wire::plan::ComposeServiceName,
        malformed: bool,
        pre_reader_error: Option<EvalExecutionError>,
        json_with_unreadable_text: bool,
        oversized_unrelated_entry: bool,
    }
    impl super::TaskEnvironmentLease for WrongArchiveLease {
        fn main_service(&self) -> &crate::model::wire::plan::ComposeServiceName {
            &self.main
        }
        fn exec(&mut self, _: super::ServiceExecRequest<'_>) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn archive(
            &mut self,
            request: super::ServiceArchiveRequest<'_>,
        ) -> Result<Box<dyn Read>, EvalExecutionError> {
            if let Some(error) = &self.pre_reader_error {
                return Err(error.clone());
            }
            if self.json_with_unreadable_text {
                if request.source.ends_with("reward.txt") {
                    return Err(EvalExecutionError::ProcessFailure(
                        "unused text reward unavailable".to_owned(),
                    ));
                }
                return Ok(Box::new(io::Cursor::new(reward_archive_with_body(
                    "reward.json",
                    br#"{"reward":1.0}"#,
                ))));
            }
            if self.oversized_unrelated_entry {
                let mut archive = tar::Builder::new(Vec::new());
                let filler = vec![b'x'; super::MAX_REWARD_ARCHIVE_BYTES as usize + 1];
                let mut header = tar::Header::new_gnu();
                header.set_size(filler.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                archive
                    .append_data(&mut header, "unrelated", filler.as_slice())
                    .unwrap();
                let mut header = tar::Header::new_gnu();
                let reward = br#"{"reward":1.0}"#;
                header.set_size(reward.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                archive
                    .append_data(&mut header, "reward.json", reward.as_slice())
                    .unwrap();
                return Ok(Box::new(io::Cursor::new(archive.into_inner().unwrap())));
            }
            if self.malformed {
                return Ok(Box::new(io::Cursor::new(vec![0xff; 512])));
            }
            let name = if request.source.ends_with("reward.txt") {
                "reward.txt"
            } else {
                "other/reward.json"
            };
            Ok(Box::new(io::Cursor::new(reward_archive(name))))
        }
        fn copy_into(
            &mut self,
            _: &crate::model::wire::plan::ComposeServiceName,
            _: &str,
            _: &str,
        ) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn stop_main(&mut self, _: Duration) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn main_image_id(&self) -> Result<&str, EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn register_verifier_container(&mut self, _: &str) {
            panic!("unexpected test case")
        }
        fn confirm_verifier_container_absent(&mut self, _: &str) {
            panic!("unexpected test case")
        }
        fn teardown(&mut self) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn teardown_after_terminal_failure(
            &mut self,
            _: Duration,
        ) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
    }
    for malformed in [false, true] {
        let mut lease = WrongArchiveLease {
            main: ComposeServiceName::main(),
            malformed,
            pre_reader_error: None,
            json_with_unreadable_text: false,
            oversized_unrelated_entry: false,
        };
        let error = super::read_reward_from_lease(&mut lease, &ComposeServiceName::main(), None, 1)
            .expect_err("untrusted Compose JSON archive cannot fall back to text");
        assert!(matches!(
            error,
            EvalExecutionError::VerifierProcessFailure {
                stage: "reward archive evidence"
            }
        ));
        assert_eq!(
            error.classified_trial_cause(),
            Some(CauseCode::VerifierFailed)
        );
    }
    for (source_error, expected_cause) in [
        (
            EvalExecutionError::BoundedOutputTooLarge,
            Some(CauseCode::VerifierFailed),
        ),
        (
            EvalExecutionError::ArtifactCollection("host archive write failed".to_owned()),
            None,
        ),
    ] {
        let mut lease = WrongArchiveLease {
            main: ComposeServiceName::main(),
            malformed: false,
            pre_reader_error: Some(source_error),
            json_with_unreadable_text: false,
            oversized_unrelated_entry: false,
        };
        let error = super::read_reward_from_lease(&mut lease, &ComposeServiceName::main(), None, 1)
            .expect_err("Compose pre-reader failure must not authorize fallback");
        assert_eq!(error.classified_trial_cause(), expected_cause);
    }
    let mut lease = WrongArchiveLease {
        main: ComposeServiceName::main(),
        malformed: false,
        pre_reader_error: None,
        json_with_unreadable_text: true,
        oversized_unrelated_entry: false,
    };
    let reward = super::read_reward_from_lease(&mut lease, &ComposeServiceName::main(), None, 0)
        .expect("valid Compose JSON must ignore an unreadable unused text fallback");
    assert_eq!(reward.metrics["reward"], 1.0);

    let mut lease = WrongArchiveLease {
        main: ComposeServiceName::main(),
        malformed: false,
        pre_reader_error: None,
        json_with_unreadable_text: false,
        oversized_unrelated_entry: true,
    };
    let error = super::read_reward_from_lease(&mut lease, &ComposeServiceName::main(), None, 0)
        .expect_err("oversized unrelated Compose tar entry cannot precede a selected reward");
    assert_eq!(
        error.classified_trial_cause(),
        Some(CauseCode::VerifierFailed)
    );
    for source in ["/logs/verifier/reward.json", "/logs/verifier/reward.txt"] {
        let error = super::read_optional_service_archive(
            Box::new(io::Cursor::new(Vec::<u8>::new())),
            source,
            None,
        )
        .expect_err("a successful empty archive cannot establish absence");
        assert!(matches!(error, EvalExecutionError::ArtifactCollection(_)));
    }
}

#[test]
fn killed_verifier_without_a_reward_is_a_verifier_failure_not_a_readback_refusal() {
    // The real case: the watcher fence killed the verifier mid-run
    // and the engine bridge accepted the resulting 137 as a valid task
    // exit status; no reward was ever written. The read reports the
    // verifier's missing reward, never a machinery refusal.
    struct AbsentRewardRuntime;
    impl DockerRuntime for AbsentRewardRuntime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }
        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn exec(&self, _: &super::DockerExecRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn copy_reward_archive_bounded(
            &self,
            _: &str,
            source: &str,
            _: Duration,
        ) -> Result<Box<dyn Read>, EvalExecutionError> {
            Err(EvalExecutionError::ArtifactNotFound(source.to_owned()))
        }
        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            panic!("unexpected test case")
        }
    }
    let workspace = tempfile::tempdir().unwrap();
    let error = read_reward_with_runtime(&AbsentRewardRuntime, "verifier", &workspace, None, 137)
        .expect_err("a killed verifier without a reward has no evidence");
    assert_eq!(
        error.classified_trial_cause(),
        Some(CauseCode::VerifierFailed)
    );
    assert!(
        error.to_string().contains("reward is missing or invalid"),
        "the verifier's missing reward is the reported failure: {error}"
    );
}

#[test]
fn selected_reward_cannot_hide_bad_suffix_or_missing_tar_terminator() {
    fn reward_archive_with_suffix(oversized: bool) -> Vec<u8> {
        let mut archive = tar::Builder::new(Vec::new());
        let reward = br#"{"reward":1.0}"#;
        let mut header = tar::Header::new_gnu();
        header.set_size(reward.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        archive
            .append_data(&mut header, "reward.json", reward.as_slice())
            .unwrap();
        if oversized {
            let filler = vec![b'x'; super::MAX_REWARD_ARCHIVE_BYTES as usize + 1];
            let mut header = tar::Header::new_gnu();
            header.set_size(filler.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            archive
                .append_data(&mut header, "unrelated", filler.as_slice())
                .unwrap();
            archive.into_inner().unwrap()
        } else {
            let mut bytes = archive.into_inner().unwrap();
            bytes.extend_from_slice(&[0xff; 512]);
            bytes
        }
    }

    let mut canonical = reward_archive_with_suffix(false);
    canonical.truncate(canonical.len() - 512);
    for compose in [false, true] {
        let reader = Box::new(io::Cursor::new(canonical.clone()));
        let selected = if compose {
            super::read_optional_service_archive(reader, "/logs/verifier/reward.json", None)
        } else {
            super::read_optional_reward_archive_entries(reader, "/logs/verifier/reward.json", None)
        }
        .expect("complete bounded tar remains admissible");
        assert_eq!(selected, Some(br#"{"reward":1.0}"#.to_vec()));
    }

    let mut missing_terminator = reward_archive_with_suffix(false);
    missing_terminator.truncate(1024);
    for bytes in [
        reward_archive_with_suffix(false),
        reward_archive_with_suffix(true),
        missing_terminator,
    ] {
        for compose in [false, true] {
            let reader = Box::new(io::Cursor::new(bytes.clone()));
            let error = if compose {
                super::read_optional_service_archive(reader, "/logs/verifier/reward.json", None)
            } else {
                super::read_optional_reward_archive_entries(
                    reader,
                    "/logs/verifier/reward.json",
                    None,
                )
            }
            .expect_err("selected reward cannot bypass archive suffix validation");
            assert!(matches!(error, EvalExecutionError::ArtifactCollection(_)));
            assert_eq!(
                super::classify_reward_archive_error(error).classified_trial_cause(),
                Some(CauseCode::VerifierFailed)
            );
        }
    }
}

#[test]
fn compose_verifier_lookup_is_bounded_without_authored_task_timeout() {
    let clock: Rc<dyn aiperf_core::clock::Clock> = crate::docker::frozen_clock::FrozenClock::new();
    let project = ComposeProjectId::new("aiperf-lookup-proof").unwrap();
    assert_eq!(
        super::compose_verifier_lookup_deadline(&clock, None, &project).unwrap(),
        super::super::super::engine_exec::PROVIDER_HANDSHAKE_TIMEOUT
    );
    let authored = super::provider_deadline_ns(&clock, Duration::from_secs(5));
    let remaining = super::compose_verifier_lookup_deadline(&clock, Some(authored), &project)
        .expect("authored budget remains bounded");
    assert!(remaining > Duration::ZERO && remaining <= Duration::from_secs(5));
}

#[test]
fn missing_reward_requires_the_complete_docker_diagnostic() {
    let source = "/logs/verifier/reward.json";
    let container = "requested-container";
    let exact = format!(
        "Error response from daemon: Could not find the file {source} in container {container}\n"
    );
    assert!(super::is_exact_missing_reward_diagnostic(
        exact.as_bytes(),
        source,
        container,
        true
    ));
    assert!(!super::is_exact_missing_reward_diagnostic(
        exact.as_bytes(),
        source,
        container,
        false
    ));
    for misleading in [
        format!("{exact}Error response from daemon: transport failed\n"),
        format!("{exact}partial"),
        exact.replace(container, "another-container"),
        exact.trim_end().to_owned(),
    ] {
        assert!(!super::is_exact_missing_reward_diagnostic(
            misleading.as_bytes(),
            source,
            container,
            true
        ));
    }
}

#[test]
fn bounded_provider_output_refuses_virtual_clock_before_spawning() {
    let mut output = Vec::new();
    let error = super::docker_output_stream_bounded(
        Rc::new(SimClock::new()),
        &[],
        "container",
        EvalExecutionPhase::Verifier,
        Duration::from_millis(10),
        &mut output,
        super::MAX_DOCKER_ARCHIVE_BYTES,
        "/nonexistent/docker-provider",
        None,
    )
    .expect_err("virtual time must not supervise a real provider process");
    assert!(matches!(error, EvalExecutionError::RuntimeContext(_)));
    assert!(output.is_empty());
}

/// A second entry for the requested reward file fails
/// closed instead of the first-wins / last-wins ambiguity the tar format
/// would otherwise allow.
#[test]
fn a_duplicate_selected_reward_entry_fails_closed() {
    fn append_file(archive: &mut tar::Builder<Vec<u8>>, name: &str, bytes: &[u8]) {
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Regular);
        header.set_mode(0o644);
        header.set_size(bytes.len() as u64);
        header.set_path(name).unwrap();
        header.set_cksum();
        archive.append(&header, bytes).unwrap();
    }

    let mut archive = tar::Builder::new(Vec::new());
    append_file(&mut archive, "reward.json", br#"{"reward": 1}"#);
    append_file(&mut archive, "reward.json", br#"{"reward": 0}"#);
    let archive = Box::new(io::Cursor::new(archive.into_inner().unwrap()));
    let error = super::read_optional_service_archive(archive, "/logs/verifier/reward.json", None)
        .expect_err("duplicate requested reward files must fail closed");
    assert!(matches!(
        error,
        EvalExecutionError::ArtifactCollection(message) if message.contains("duplicate requested files")
    ));
}

/// The selected entry's own size cap refuses content past
/// `MAX_REWARD_BYTES` (1 MiB — the constant is
/// module-private, so the boundary is pinned here by value) while content at
/// exactly the cap is admitted.
#[test]
fn the_selected_reward_entry_size_cap_is_enforced_at_the_boundary() {
    fn archive_with_reward_bytes(size: usize) -> Box<dyn Read> {
        let mut archive = tar::Builder::new(Vec::new());
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Regular);
        header.set_mode(0o644);
        header.set_size(size as u64);
        header.set_path("reward.json").unwrap();
        header.set_cksum();
        archive
            .append(&header, vec![b'0'; size].as_slice())
            .unwrap();
        Box::new(io::Cursor::new(archive.into_inner().unwrap()))
    }

    let error = super::read_optional_service_archive(
        archive_with_reward_bytes(1_048_577),
        "/logs/verifier/reward.json",
        None,
    )
    .expect_err("a selected entry past the cap must fail closed");
    assert!(matches!(
        error,
        EvalExecutionError::ArtifactCollection(message) if message.contains("exceeds the maximum size")
    ));

    let read = super::read_optional_service_archive(
        archive_with_reward_bytes(1_048_576),
        "/logs/verifier/reward.json",
        None,
    )
    .expect("content at exactly the cap is admitted");
    assert_eq!(read.map(|bytes| bytes.len()), Some(1_048_576));
}
