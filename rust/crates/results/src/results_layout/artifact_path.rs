// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Logical artifact names addressable over HTTP, not local output-path admission.
//!
//! Callers encode each path segment and filesystem servers additionally enforce
//! their platform's opener rules. Spaces and Unicode are valid artifact names.

use super::markers::SWEEP_HARVEST_STAGING_NAME;
use super::{PROCESSING_MARKER_NAME, READY_MARKER_NAME, SWEEP_HARVEST_SENTINEL_NAME};

/// Whether a logical artifact route excludes traversal, private stores and markers.
///
/// This is not sufficient validation for writing a local file: platform-specific
/// path prefixes, no-follow opening and destination containment remain separate.
pub fn is_addressable_artifact_path(value: &str) -> bool {
    let mut components = value.split('/');
    let _ = components.next_back();
    let is_private_store_path = components.any(|part| {
        part.get(..".aiperf-server-metrics-".len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(".aiperf-server-metrics-"))
    });
    !value.is_empty()
        && value.len() <= 1024
        && !is_private_store_path
        && value.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && !part.eq_ignore_ascii_case(READY_MARKER_NAME)
                && !part.eq_ignore_ascii_case(PROCESSING_MARKER_NAME)
                && !part.eq_ignore_ascii_case(SWEEP_HARVEST_SENTINEL_NAME)
                && !part.eq_ignore_ascii_case(SWEEP_HARVEST_STAGING_NAME)
                && !part.chars().any(char::is_control)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_routes_preserve_space_unicode_and_safe_unrelated_names() {
        for name in [
            "my bench.json",
            "測定 λ.json",
            "diagnostic note.txt",
            "checkpoints/state.json",
            ".named.json",
            "percent%question?.json",
        ] {
            assert!(is_addressable_artifact_path(name), "{name}");
        }
    }

    #[test]
    fn logical_routes_refuse_traversal_markers_controls_and_private_store_parents() {
        for name in [
            "",
            "/root.json",
            "../secret",
            "a/../secret",
            "a/./b",
            "a//b",
            "line\nbreak.json",
            "nul\0.json",
            ".aiperf_results_ready.json",
            "nested/.AIPERF_RESULTS_PROCESSING.JSON",
            ".aiperf_sweep_harvest_complete.json",
            "sweep_aggregate/.AIPERF_SWEEP_HARVEST_COMPLETE.JSON",
            ".aiperf_sweep_harvest_complete.tmp",
            "sweep_aggregate/.AIPERF_SWEEP_HARVEST_COMPLETE.TMP",
            ".aiperf-server-metrics-private/secret.json",
        ] {
            assert!(!is_addressable_artifact_path(name), "{name:?}");
        }
    }
}
