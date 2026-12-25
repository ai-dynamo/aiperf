// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CLI build script.

mod build_git;
mod build_identity;
mod build_support;

use std::path::PathBuf;

fn main() {
    // Emitted for the `AIPERF_HOST_*` entries `config_env.rs` registers: cargo
    // re-exports them into every `cargo run`/`cargo test` child, and nothing in
    // the tree reads them at runtime.
    //
    // The target triple is the real one — cargo hands it to every build script
    // for free. The compiler digest is deliberately empty: hashing the ~100 MB
    // invoking `rustc` on every build is not worth paying for a value nothing
    // acts on.
    let target = std::env::var("TARGET").unwrap_or_default();
    println!("cargo:rustc-env=AIPERF_HOST_TARGET={target}");
    println!("cargo:rustc-env=AIPERF_HOST_RUSTC_EXE_DIGEST=");
    println!("cargo:rerun-if-env-changed=TARGET");

    embed_git_metadata();
    build_identity::emit();
}

/// Stamp the revision and dirty flag and register the git rebuild triggers;
/// `build_git` owns the decision so its tests can pin the directive set.
fn embed_git_metadata() {
    // Cargo always sets the crate directory; `.` keeps a hand-run script usable.
    let dir =
        std::env::var_os("CARGO_MANIFEST_DIR").map_or_else(|| PathBuf::from("."), PathBuf::from);
    let metadata = build_git::probe(&dir);
    println!("cargo:rustc-env=AIPERF_GIT_SHA={}", metadata.sha);
    println!(
        "cargo:rustc-env=AIPERF_GIT_DIRTY={}",
        u8::from(metadata.dirty)
    );
    for directive in metadata.rerun_directives() {
        println!("{directive}");
    }
}
