// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle server-metrics, GPU-telemetry, and live-streaming lines.
//!
//! Endpoint and source strings are display identities the emitter has
//! already redacted; these events only spell them.

use std::fmt;
use std::path::Path;

use super::oracle_level;
use crate::cpython_compat::repr::str_list_repr;

/// `Server Metrics: Discovered N endpoints: [...]` over the redacted display
/// URLs (oracle).
pub struct ServerMetricsDiscovered<'a> {
    /// The discovered endpoint display URLs, in order.
    pub endpoints: &'a [String],
}

impl fmt::Display for ServerMetricsDiscovered<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Server Metrics: Discovered {} endpoints: {}",
            self.endpoints.len(),
            str_list_repr(self.endpoints)
        )
    }
}

/// `Server Metrics: Capturing baseline metrics...` (oracle).
pub struct ServerMetricsCapturingBaseline;

impl fmt::Display for ServerMetricsCapturingBaseline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Server Metrics: Capturing baseline metrics...")
    }
}

/// The controller's server-metrics status line (oracle).
pub enum ServerMetricsStatus<'a> {
    /// `Server metrics disabled[ - reason]`.
    Disabled {
        /// Why no collector runs.
        reason: Option<&'a str>,
    },
    /// `Server metrics enabled - R/C endpoint(s) reachable.`
    Enabled {
        /// Reachable endpoints.
        reachable: usize,
        /// Configured endpoints.
        configured: usize,
    },
}

impl fmt::Display for ServerMetricsStatus<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled { reason } => {
                f.write_str("Server metrics disabled")?;
                match reason.filter(|reason| !reason.is_empty()) {
                    Some(reason) => write!(f, " - {reason}"),
                    None => Ok(()),
                }
            }
            Self::Enabled {
                reachable,
                configured,
            } => write!(
                f,
                "Server metrics enabled - {reachable}/{configured} endpoint(s) reachable."
            ),
        }
    }
}

/// `Unreachable endpoints: a, b`, the server-metrics endpoints that failed
/// the reachability probe (oracle).
pub struct UnreachableEndpoints<'a> {
    /// The unreachable endpoint display URLs.
    pub endpoints: &'a [String],
}

impl fmt::Display for UnreachableEndpoints<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Unreachable endpoints: {}", self.endpoints.join(", "))
    }
}

/// `Server Metrics: Started N collector(s) successfully` (oracle).
pub struct ServerMetricsCollectorsStarted {
    /// Collectors started.
    pub count: usize,
}

impl fmt::Display for ServerMetricsCollectorsStarted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Server Metrics: Started {} collector(s) successfully",
            self.count
        )
    }
}

/// `Waiting <seconds>s for server metrics flush period (<reason>)...` (oracle).
pub struct ServerMetricsFlushWait {
    /// Remaining settling time in seconds.
    pub seconds: f64,
    /// The completed phase boundary being awaited.
    pub reason: &'static str,
}

impl fmt::Display for ServerMetricsFlushWait {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.reason == "warmup phase complete" {
            write!(
                f,
                "Waiting {:.1}s for server metrics flush before ending warmup...",
                self.seconds
            )
        } else {
            write!(
                f,
                "Waiting {:.1}s for server metrics flush period ({})...",
                self.seconds, self.reason
            )
        }
    }
}

/// The final-scrape notice at a phase's end (oracle).
pub enum ServerMetricsFinalScrape {
    /// `Server Metrics: Warmup complete, capturing final warmup metrics...`
    Warmup,
    /// `Server Metrics: Profiling complete, capturing final metrics...`
    Profiling,
}

impl fmt::Display for ServerMetricsFinalScrape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Warmup => "Server Metrics: Warmup complete, capturing final warmup metrics...",
            Self::Profiling => "Server Metrics: Profiling complete, capturing final metrics...",
        })
    }
}

/// `GPU Telemetry: {source} is not reachable` (oracle).
pub struct GpuTelemetrySourceUnreachable<'a> {
    /// The source in the oracle's URL spelling.
    pub source: &'a str,
}

impl fmt::Display for GpuTelemetrySourceUnreachable<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GPU Telemetry: {} is not reachable", self.source)
    }
}

/// The controller's GPU telemetry status line (oracle).
pub enum DcgmTelemetryStatus<'a> {
    /// `DCGM telemetry skipped[: reason]`.
    Skipped {
        /// Why telemetry is off.
        reason: Option<&'a str>,
    },
    /// `DCGM telemetry enabled - R/C endpoint(s) reachable`.
    Enabled {
        /// Reachable endpoints.
        reachable: usize,
        /// Configured endpoints as the oracle displays them.
        configured: usize,
    },
}

impl fmt::Display for DcgmTelemetryStatus<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Skipped { reason } => {
                f.write_str("DCGM telemetry skipped")?;
                match reason.filter(|reason| !reason.is_empty()) {
                    Some(reason) => write!(f, ": {reason}"),
                    None => Ok(()),
                }
            }
            Self::Enabled {
                reachable,
                configured,
            } => write!(
                f,
                "DCGM telemetry enabled - {reachable}/{configured} endpoint(s) reachable"
            ),
        }
    }
}

/// `GPU telemetry export enabled: {path}` (oracle).
pub struct GpuTelemetryExportEnabled<'a> {
    /// The absolute GPU telemetry export path.
    pub path: &'a Path,
}

impl fmt::Display for GpuTelemetryExportEnabled<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GPU telemetry export enabled: {}", self.path.display())
    }
}

/// The live telemetry processor's disabled notice when neither OTLP nor
/// MLflow live streaming is configured (oracle).
pub struct TelemetryStreamingDisabled;

impl fmt::Display for TelemetryStreamingDisabled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(
            "Telemetry streaming is disabled (set --otel-url and/or --mlflow-tracking-uri to enable)",
        )
    }
}

oracle_level!(Info:
    ServerMetricsDiscovered<'_>,
    ServerMetricsCapturingBaseline,
    ServerMetricsStatus<'_>,
    ServerMetricsCollectorsStarted,
    ServerMetricsFlushWait,
    ServerMetricsFinalScrape,
    DcgmTelemetryStatus<'_>,
    GpuTelemetryExportEnabled<'_>,
    TelemetryStreamingDisabled,
);
oracle_level!(Warning: UnreachableEndpoints<'_>, GpuTelemetrySourceUnreachable<'_>);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::oracle_log::{OracleLevel, OracleLogEvent};

    #[test]
    fn server_metrics_lines_match_the_oracle() {
        let endpoints = vec!["http://127.0.0.1:8000/metrics".to_owned()];
        let discovered = ServerMetricsDiscovered {
            endpoints: &endpoints,
        };
        assert_eq!(
            discovered.to_string(),
            "Server Metrics: Discovered 1 endpoints: ['http://127.0.0.1:8000/metrics']"
        );
        assert_eq!(discovered.level(), OracleLevel::Info);
        assert_eq!(
            ServerMetricsCapturingBaseline.to_string(),
            "Server Metrics: Capturing baseline metrics..."
        );
        assert_eq!(
            ServerMetricsStatus::Disabled {
                reason: Some("no Prometheus endpoints reachable")
            }
            .to_string(),
            "Server metrics disabled - no Prometheus endpoints reachable"
        );
        assert_eq!(
            ServerMetricsStatus::Disabled { reason: None }.to_string(),
            "Server metrics disabled"
        );
        assert_eq!(
            ServerMetricsStatus::Enabled {
                reachable: 1,
                configured: 2
            }
            .to_string(),
            "Server metrics enabled - 1/2 endpoint(s) reachable."
        );
        let unreachable = vec![
            "http://a:1/metrics".to_owned(),
            "http://b:2/metrics".to_owned(),
        ];
        let unreachable = UnreachableEndpoints {
            endpoints: &unreachable,
        };
        assert_eq!(
            unreachable.to_string(),
            "Unreachable endpoints: http://a:1/metrics, http://b:2/metrics"
        );
        assert_eq!(unreachable.level(), OracleLevel::Warning);
        assert_eq!(
            ServerMetricsCollectorsStarted { count: 1 }.to_string(),
            "Server Metrics: Started 1 collector(s) successfully"
        );
        assert_eq!(
            ServerMetricsFlushWait {
                seconds: 1.999873,
                reason: "warmup phase complete",
            }
            .to_string(),
            "Waiting 2.0s for server metrics flush before ending warmup..."
        );
        assert_eq!(
            ServerMetricsFlushWait {
                seconds: 1.999873,
                reason: "profiling complete",
            }
            .to_string(),
            "Waiting 2.0s for server metrics flush period (profiling complete)..."
        );
        assert_eq!(
            ServerMetricsFinalScrape::Warmup.to_string(),
            "Server Metrics: Warmup complete, capturing final warmup metrics..."
        );
        assert_eq!(
            ServerMetricsFinalScrape::Profiling.to_string(),
            "Server Metrics: Profiling complete, capturing final metrics..."
        );
    }

    #[test]
    fn gpu_telemetry_and_streaming_lines_match_the_oracle() {
        let unreachable = GpuTelemetrySourceUnreachable {
            source: "http://localhost:9400/metrics",
        };
        assert_eq!(
            unreachable.to_string(),
            "GPU Telemetry: http://localhost:9400/metrics is not reachable"
        );
        assert_eq!(unreachable.level(), OracleLevel::Warning);
        assert_eq!(
            DcgmTelemetryStatus::Skipped {
                reason: Some("no telemetry sources reachable")
            }
            .to_string(),
            "DCGM telemetry skipped: no telemetry sources reachable"
        );
        assert_eq!(
            DcgmTelemetryStatus::Enabled {
                reachable: 1,
                configured: 2
            }
            .to_string(),
            "DCGM telemetry enabled - 1/2 endpoint(s) reachable"
        );
        assert_eq!(
            GpuTelemetryExportEnabled {
                path: Path::new("/runs/a/gpu_telemetry_export.jsonl")
            }
            .to_string(),
            "GPU telemetry export enabled: /runs/a/gpu_telemetry_export.jsonl"
        );
        assert_eq!(
            TelemetryStreamingDisabled.to_string(),
            "Telemetry streaming is disabled (set --otel-url and/or --mlflow-tracking-uri to enable)"
        );
        assert_eq!(TelemetryStreamingDisabled.level(), OracleLevel::Info);
    }
}
