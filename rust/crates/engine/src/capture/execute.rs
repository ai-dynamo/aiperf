// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Execute ownership within this subsystem.

/// The remedy every live-exporter refusal or skip on a virtual clock names.
///
/// `aiperf profile --dry-run` selects its wall clock with `--dry-run-clock
/// real`, and that is the only surface this remedy covers.
pub const VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY: &str =
    "run on a real clock instead: `--dry-run-clock real` with `aiperf profile --dry-run`";

pub mod branch_stats;
pub mod capture;
pub mod capture_service;
pub mod console_summary;
pub mod live_fanout;
pub mod live_presentation;
pub mod live_publisher;
#[cfg(feature = "mlflow")]
pub mod mlflow_stream;
#[cfg(feature = "otel")]
pub mod otel_stream;
pub mod prefix_cache;
pub mod sharded_live;
pub mod terminal_capture;
pub mod worker_group_live;

#[cfg(test)]
mod tests {
    use super::VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY;

    /// Boundary control for the truthful remedy contract: the native profile
    /// spelling is named, and no flag the surface does not accept is
    /// advertised as a live-export remedy.
    #[test]
    fn virtual_clock_remedy_names_only_the_native_profile_spelling() {
        assert!(
            VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY.contains("--dry-run-clock real"),
            "{VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY}"
        );
        assert!(
            VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY.contains("aiperf profile --dry-run"),
            "{VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY}"
        );
        assert!(
            !VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY.contains("--mode online"),
            "`--mode online` is not a live-export remedy: {VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY}"
        );
    }
}
