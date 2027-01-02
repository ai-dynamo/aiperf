// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Execute the build script's git revision and rebuild-trigger regressions.

#[path = "../../build_git.rs"]
mod build_script;

/// The mock server's build script keeps a byte-identical copy of this module
/// (a package cannot attach a sibling package's file and still be vendored),
/// so the copies' tests prove one behaviour only while they stay identical.
#[test]
fn mock_server_build_git_copy_is_identical() {
    assert!(
        include_str!("../../build_git.rs") == include_str!("../../../mock-server/build_git.rs"),
        "the aiperf and mock-server build_git.rs copies diverged; apply the change to both"
    );
}
