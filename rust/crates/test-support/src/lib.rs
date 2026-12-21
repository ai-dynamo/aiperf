// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared test helpers for the AIPerf workspace.
//!
//! This crate is a dev-dependency only. Every shared test helper has one
//! compiled copy and one public API here. Feature-gated modules keep heavyweight
//! dependencies out of consumers that do not need them: `tracing` (log
//! capture), `media` (JPEG fixtures) and `tls` (a private CA and recording
//! HTTPS peer for trust proofs).
//!
//! A helper that needs an AIPerf type is not here: it is a `test_util` module
//! of the crate that owns the type, behind that crate's `test-util` feature.
//! This crate names no workspace package.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test support code"
)]

use std::path::{Path, PathBuf};

pub mod artifact_json;
pub mod env_guard;
pub mod git_fixture;
pub mod isolation;
#[cfg(feature = "media")]
pub mod media;
pub mod mock_hub;
pub mod native_executable;
#[cfg(feature = "tls")]
pub mod private_tls;
pub mod scratch;
pub mod supervised_child;
pub mod timing_helpers;
#[cfg(feature = "tracing")]
pub mod tracing_capture;
#[cfg(windows)]
pub mod windows_acl;

/// The Python-oracle scheduling golden captured at revision `62510dc2b`,
/// shared by the CLI end-to-end suite and the runtime scheduling parity suite.
pub const SCHEDULING_PYTHON_62510DC2B: &str =
    include_str!("../fixtures/scheduling_python_62510dc2b.json");

/// The repository root, located from this crate's manifest directory.
///
/// Tests that need repository-level assets (contracts, deploy manifests,
/// fixtures owned by another crate) resolve them from here instead of hopping
/// out of their own crate with `CARGO_MANIFEST_DIR` joined to `..` segments,
/// which silently breaks whenever a crate moves.
pub fn workspace_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .ancestors()
        .find(|dir| dir.join("Cargo.lock").is_file() && dir.join("crates").is_dir())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| {
            panic!(
                "no workspace root (Cargo.lock beside crates/) above {}",
                manifest_dir.display()
            )
        })
}
