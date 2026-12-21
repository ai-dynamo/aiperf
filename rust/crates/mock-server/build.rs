// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mock server build script.

mod build_git;

use std::path::PathBuf;

fn main() {
    embed_git_metadata();
}

/// Stamp the revision, dirty flag and composed version string and register
/// the git rebuild triggers; `build_git` owns the decision so its tests can pin
/// the directive set.
fn embed_git_metadata() {
    // Cargo always sets the crate directory; `.` keeps a hand-run script usable.
    let dir =
        std::env::var_os("CARGO_MANIFEST_DIR").map_or_else(|| PathBuf::from("."), PathBuf::from);
    let metadata = build_git::probe(&dir);
    emit_git_metadata(&metadata.sha, metadata.dirty);
    for directive in metadata.rerun_directives() {
        println!("{directive}");
    }
}

fn emit_git_metadata(sha: &str, dirty: bool) {
    println!("cargo:rustc-env=AIPERF_GIT_SHA={sha}");
    println!("cargo:rustc-env=AIPERF_GIT_DIRTY={}", u8::from(dirty));
    // clap's `version` attribute needs a `&'static str`, so the version
    // string is composed here at compile time: the package version plus the
    // git revision (and `-dirty` marker), or the bare package version when
    // the revision is unknown.
    let version = std::env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let revision = match (sha.is_empty(), dirty) {
        (true, _) => String::new(),
        (false, true) => format!("{sha}-dirty"),
        (false, false) => sha.to_owned(),
    };
    let version_string = if revision.is_empty() {
        version
    } else {
        format!("{version} ({revision})")
    };
    println!("cargo:rustc-env=AIPERF_VERSION={version_string}");
}
