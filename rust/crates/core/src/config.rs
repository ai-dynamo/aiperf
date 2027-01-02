// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared typed Config-v2 model for AIPerf.
//!
//! This crate holds the typed benchmark domain object, its protocol-v2 wire
//! projection, and the shared offline cross-field pass ([`validate`]) that
//! rejects a lowered config before execution. It exposes a schema-version
//! anchor, [`schema_version`], alongside the [`model`] submodules.
//!
//! Consumers import this crate directly; there is no engine-side seam module
//! that forwards it.

pub mod authoring;
pub mod aws_regions;
pub mod decode_diagnostics;
pub mod failure;
pub mod logging;
pub mod model;
pub mod plugin_id;
pub mod redact;
pub mod sagemaker;
pub mod validate;

/// Returns the Config-v2 schema version string this crate targets.
pub fn schema_version() -> &'static str {
    "2.0"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_version_is_2_0() {
        assert_eq!(schema_version(), "2.0");
    }
}
