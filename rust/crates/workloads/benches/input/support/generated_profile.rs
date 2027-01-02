// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Profile selection shared by the whole-load bench and its integration tests.

use std::path::Path;

use anyhow::Context as _;
use serde_json::json;

/// Selected profile bytes and the provenance emitted in the receipt.
pub struct Profile {
    /// Exact UTF-8 input copied into the benchmark workdir.
    pub text: String,
    /// Receipt object distinguishing synthetic input from an original profile.
    pub source: serde_json::Value,
}

/// Use synthetic input only when no override was requested. A requested profile
/// keeps the production reader's no-follow and 1 MiB regular-file bound.
pub fn load_profile(
    requested: Option<&Path>,
    synthetic: impl FnOnce() -> String,
) -> anyhow::Result<Profile> {
    let Some(requested) = requested else {
        return Ok(Profile {
            text: synthetic(),
            source: json!({"kind": "synthetic"}),
        });
    };
    let path = std::path::absolute(requested)
        .context("resolve AIPERF_GENAGENT_BENCH_PROFILE source path")?;
    let bytes = aiperf_core::fsio::artifact_file::read_no_follow_bounded(&path, 1024 * 1024)
        .context("read AIPERF_GENAGENT_BENCH_PROFILE (regular non-symlink file, at most 1 MiB)")?;
    let text = String::from_utf8(bytes).context("AIPERF_GENAGENT_BENCH_PROFILE must be UTF-8")?;
    Ok(Profile {
        text,
        source: json!({"kind": "profile", "path": path.display().to_string()}),
    })
}
