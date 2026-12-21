// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Embed the distributed-join executable identity (source, lockfile and feature
//! digests) without requiring Git metadata.
//!
//! The stamp is generated here, in the composition root, and `main` installs it
//! into `aiperf-engine` at process start. Only this package's targets read the
//! generated file, so a source edit reruns this script and relinks `aiperf`
//! without recompiling the engine or anything else below it.

use std::env;
use std::fs;
use std::path::PathBuf;

use crate::build_support;

/// Write `aiperf_build_identity.rs` into `OUT_DIR`; any error fails the build.
pub fn emit() {
    if let Err(error) = generate() {
        // `build_support` errors never interpolate input paths or TOML text.
        eprintln!("error: distributed build identity: {error}");
        std::process::exit(1);
    }
}

fn generate() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-env-changed=AIPERF_BUILD_SOURCE_ROOT");
    let root_input = env::var_os("AIPERF_BUILD_SOURCE_ROOT");
    let manifest =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("missing manifest directory")?);
    let stamps = build_support::source_stamps(root_input.as_deref(), &manifest)?;
    for path in &stamps.watched {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    for warning in &stamps.warnings {
        println!("cargo:warning={warning}");
    }
    let (source, lockfile, provenance) = (stamps.source, stamps.lockfile, stamps.provenance);
    // Only `aiperf`'s own CARGO_FEATURE_* set: the digest identifies the `aiperf`
    // feature configuration, which determines the engine's features in every
    // product build. Engine features enabled directly (`-p aiperf --features
    // aiperf-engine/<x>`, or a `cargo test` build that unifies engine `test-util`
    // through dev-dependencies) are not seen and yield an equal stamp.
    let features = env::vars_os()
        .filter_map(|(name, _)| name.into_string().ok())
        .filter_map(|name| name.strip_prefix("CARGO_FEATURE_").map(str::to_owned))
        .collect();
    let version = env::var("CARGO_PKG_VERSION")?;
    let features = build_support::feature_identity(&version, features);
    let generated = format!(
        "pub(crate) const BUILD_SOURCE_TREE: [u8; 32] = {source:?};\n\
         pub(crate) const BUILD_LOCKFILE: [u8; 32] = {lockfile:?};\n\
         pub(crate) const BUILD_FEATURES: [u8; 32] = {features:?};\n\
         pub(crate) const BUILD_SOURCE_PROVENANCE: &str = {provenance:?};\n"
    );
    let output = PathBuf::from(env::var_os("OUT_DIR").ok_or("missing build output directory")?);
    fs::write(output.join("aiperf_build_identity.rs"), generated)?;
    Ok(())
}
