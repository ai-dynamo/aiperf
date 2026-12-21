// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded FIFO refusal through the frozen artifact boundary.

use crate::model::wire::artifacts::{ArtifactError, FrozenArtifact, FrozenFileBoundaryProbe};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use std::{ffi::CString, fs, thread::sleep};

#[test]
fn frozen_fifo_validation_and_read_are_bounded_and_refused() {
    const CHILD: &str = "AIPERF_ARTIFACT_FIFO_CHILD";
    if let Some(proof) = std::env::var_os(CHILD) {
        let root = tempfile::tempdir().unwrap();
        let directory = FrozenFileBoundaryProbe::open_directory(root.path()).unwrap();
        let path = CString::new(root.path().join("fifo").as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: the test-owned path is NUL-terminated.
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
        let artifact: FrozenArtifact = serde_json::from_value(serde_json::json!({
            "digest": ArtifactDigest::parse(format!("blake3:{}", blake3::hash(b""))).unwrap(),
            "length": 0,
        }))
        .unwrap();
        assert!(matches!(
            FrozenFileBoundaryProbe::validate(&directory, "fifo", &artifact),
            Err(ArtifactError::StagingValidation(_))
        ));
        assert!(matches!(
            FrozenFileBoundaryProbe::read(&directory, "fifo", &artifact),
            Err(ArtifactError::StagingValidation(_))
        ));
        fs::write(proof, b"fifo-refused").unwrap();
        return;
    }
    // A subprocess bounds blocking opens; its proof also rejects empty test selection.
    let proof_root = tempfile::tempdir().unwrap();
    let proof = proof_root.path().join("fifo-proof");
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            &format!(
                "{}::frozen_fifo_validation_and_read_are_bounded_and_refused",
                module_path!().split_once("::").unwrap().1
            ),
            "--nocapture",
        ])
        .env(CHILD, &proof)
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success(), "FIFO child: {status}");
            assert_eq!(fs::read(&proof).unwrap(), b"fifo-refused");
            break;
        }
        if std::time::Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("FIFO validation blocked past its deadline");
        }
        sleep(std::time::Duration::from_millis(10));
    }
}
