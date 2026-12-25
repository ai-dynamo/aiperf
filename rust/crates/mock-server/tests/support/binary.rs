// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Locate the `aiperf-mock-server` binary for the integration suites.
//!
//! `env!("CARGO_BIN_EXE_aiperf-mock-server")` is the documented way to reach a
//! package's own binary from an integration test, and it is defined for a
//! package-scoped run of this target. It is not defined when the `--test
//! integration` target filter is applied workspace-wide (`cargo test
//! --workspace --test integration`), which compiles this target without
//! building the package's binaries. No CI lane runs that shape, but a local or
//! tooling invocation can. Resolving the path at run time keeps the suites
//! compiling and running under either shape, and still prefers Cargo's variable
//! when it is present.

use std::path::PathBuf;

/// Absolute path to the `aiperf-mock-server` binary under test.
///
/// Resolution order: an explicit `AIPERF_MOCK_SERVER_BIN` override, Cargo's
/// `CARGO_BIN_EXE_aiperf-mock-server`, then the binary sitting next to the
/// test executable (`<target>/<profile>/deps/<test>` -> `<target>/<profile>/`).
pub fn mock_server_bin() -> PathBuf {
    if let Some(path) = std::env::var_os("AIPERF_MOCK_SERVER_BIN") {
        return PathBuf::from(path);
    }
    if let Some(path) = std::env::var_os("CARGO_BIN_EXE_aiperf-mock-server") {
        return PathBuf::from(path);
    }
    let name = format!("aiperf-mock-server{}", std::env::consts::EXE_SUFFIX);
    let mut dir = std::env::current_exe().expect("test executable path");
    for _ in 0..3 {
        if !dir.pop() {
            break;
        }
        let candidate = dir.join(&name);
        if candidate.is_file() {
            return candidate;
        }
    }
    panic!(
        "aiperf-mock-server not found next to {}; set AIPERF_MOCK_SERVER_BIN",
        std::env::current_exe()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|_| "<unknown>".to_string())
    );
}
