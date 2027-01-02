// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::model::core::{TaskHealthRecord, TaskVerdict};

#[test]
fn broken_task_requires_evidence_before_quarantine() {
    let digest = ArtifactDigest::parse(format!("blake3:{}", "a".repeat(64))).unwrap();
    assert!(TaskHealthRecord::new(TaskVerdict::Broken, vec![]).is_err());
    assert_eq!(
        TaskHealthRecord::new(TaskVerdict::Broken, vec![digest])
            .unwrap()
            .verdict,
        TaskVerdict::Broken
    );
}
