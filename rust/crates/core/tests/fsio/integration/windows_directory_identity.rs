// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Attribute-only directory opens key on the followed directory's native identity.

use aiperf_core::fsio::windows_nt::{file_identity, open_directory_attributes_following};

#[test]
fn attribute_only_directory_open_retains_identity_and_refuses_files() {
    let root = tempfile::tempdir().unwrap();
    let first = open_directory_attributes_following(root.path()).unwrap();
    let second = open_directory_attributes_following(&root.path().join(".")).unwrap();
    assert_eq!(
        file_identity(&first).unwrap(),
        file_identity(&second).unwrap()
    );
    let file = root.path().join("artifact.json");
    std::fs::write(&file, b"retained bytes").unwrap();
    assert!(open_directory_attributes_following(&file).is_err());
    assert_eq!(std::fs::read(file).unwrap(), b"retained bytes");
}
