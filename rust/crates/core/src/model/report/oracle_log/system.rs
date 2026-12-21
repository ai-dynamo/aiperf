// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle CLI-runner and system-controller lines.

use std::fmt;

use super::oracle_level;

/// `Starting AIPerf System`.
pub struct SystemStarting;

impl fmt::Display for SystemStarting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Starting AIPerf System")
    }
}

/// `AIPerf System is PROFILING`, logged when request execution begins,
/// including warmup when configured.
pub struct SystemProfiling;

impl fmt::Display for SystemProfiling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AIPerf System is PROFILING")
    }
}

/// An observed native run stage, named like the oracle controller's state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemStage {
    /// Before execution resources begin preparation.
    Initializing,
    /// Input and execution resources are being prepared.
    Configuring,
    /// Input, endpoint readiness and sidecars are ready.
    Ready,
    /// Request execution has begun, including warmup when configured.
    Profiling,
    /// All execution records are available for final processing.
    Processing,
    /// Final report processing is complete and resources are stopping.
    Stopping,
    /// Run-owned resources have stopped.
    Shutdown,
}

impl fmt::Display for SystemStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Initializing => "initializing",
            Self::Configuring => "configuring",
            Self::Ready => "ready",
            Self::Profiling => "profiling",
            Self::Processing => "processing",
            Self::Stopping => "stopping",
            Self::Shutdown => "shutdown",
        })
    }
}

/// A real run-stage transition.
pub struct SystemStateChanged {
    /// The stage being left.
    pub previous: SystemStage,
    /// The stage actually entered.
    pub current: SystemStage,
}

impl fmt::Display for SystemStateChanged {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "System state: {} -> {}", self.previous, self.current)
    }
}

/// Native configuration has begun.
pub struct SystemConfiguring;

impl fmt::Display for SystemConfiguring {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AIPerf System is CONFIGURING")
    }
}

/// Native input, readiness and execution resources are ready.
pub struct SystemConfigured;

impl fmt::Display for SystemConfigured {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AIPerf System is CONFIGURED")
    }
}

/// Preparation of native execution resources begins.
pub struct NativeResourcesConfiguring;

impl fmt::Display for NativeResourcesConfiguring {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Configuring native execution resources to start profiling")
    }
}

/// Native runtime-resource setup elapsed time.
pub struct NativeResourcesConfigured {
    /// Measured setup wall-clock seconds, not benchmark sample time.
    pub seconds: f64,
}

impl fmt::Display for NativeResourcesConfigured {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Native execution resources configured in {:.2} seconds",
            self.seconds
        )
    }
}

/// The first aggregate execution phase has actually started.
pub struct NativeExecutionStarted;

impl fmt::Display for NativeExecutionStarted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Native profiling execution started")
    }
}

/// The caller is about to await the native execution result.
pub struct WaitingForNativeResults;

impl fmt::Display for WaitingForNativeResults {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Waiting for native execution results")
    }
}

/// Request execution is complete before final result processing.
pub struct NativeExecutionComplete;

impl fmt::Display for NativeExecutionComplete {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Native inference execution complete, processing results...")
    }
}

/// Final execution records are available.
pub struct RecordsProcessing;

impl fmt::Display for RecordsProcessing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Received all records, processing now...")
    }
}

/// Native final result processing is complete.
pub struct RecordsFinalized;

impl fmt::Display for RecordsFinalized {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Record result processing completed")
    }
}

/// All result work is complete before real shutdown.
pub struct AllResultsReceived;

impl fmt::Display for AllResultsReceived {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("All results received, initiating shutdown")
    }
}

/// Native-only dashboard fallback, emitted after the bootstrap logging handoff
/// so its single console record is not mirrored onto the same terminal.
pub struct DashboardUnavailable {
    /// The dashboard startup error; normal log redaction remains in force.
    pub error: String,
}

impl fmt::Display for DashboardUnavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "could not start the dashboard; showing standard progress instead error={}",
            self.error
        )
    }
}

/// The `--osl` without `ignore_eos`/`min_tokens` advisory.
pub struct OslWithoutIgnoreEos;

impl fmt::Display for OslWithoutIgnoreEos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(
            "Using --osl without ignore_eos or min_tokens in --extra-inputs. \
             Output sequence length cannot be guaranteed unless the server honors these parameters. \
             Consider: --extra-inputs ignore_eos:true (generate until max_tokens) \
             or --extra-inputs min_tokens:<value> (set minimum output length).",
        )
    }
}

/// The resolved truncation-ending policy and where its value came from.
pub struct EndConversationOnTruncationEnabled {
    /// `explicitly set`, or `default for <public/custom loader name>`.
    pub source: String,
}

impl fmt::Display for EndConversationOnTruncationEnabled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "end_conversation_on_truncation enabled ({}): a conversation ends after any turn \
             truncated by the output-token cap, and its remaining turns are skipped",
            self.source
        )
    }
}

/// `ignore_eos` would make every conversation end after its first turn.
pub struct IgnoreEosWithEndConversationOnTruncation;

impl fmt::Display for IgnoreEosWithEndConversationOnTruncation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(
            "ignore_eos is set while end_conversation_on_truncation is enabled: every turn will \
             run to the output-token cap, so every multi-turn conversation ends after its first \
             turn. Drop ignore_eos or pass --no-end-conversation-on-truncation.",
        )
    }
}

/// The accuracy-mode-without-`temperature=0` advisory.
///
/// The oracle's `warn_accuracy_temperature` in `cli_utils.py`, logged from the
/// system controller's constructor right after the `--osl` advisory when
/// accuracy mode is enabled and `--extra-inputs` does not pin
/// `temperature: 0`.
pub struct AccuracyWithoutTemperature;

impl fmt::Display for AccuracyWithoutTemperature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(
            "Running accuracy benchmark without temperature=0 in --extra-inputs. \
             Most LLM servers default to temperature=1.0, introducing random sampling and run-to-run variance. \
             For reproducible results matching lighteval, add: --extra-inputs '{\"temperature\": 0}'",
        )
    }
}

oracle_level!(Info: SystemProfiling, SystemStateChanged, SystemConfiguring, SystemConfigured,
    NativeResourcesConfiguring, NativeResourcesConfigured, RecordsProcessing, RecordsFinalized,
    AllResultsReceived, NativeExecutionStarted, WaitingForNativeResults, NativeExecutionComplete);
oracle_level!(Warning: DashboardUnavailable);
oracle_level!(Info @ super::python_logger::SINGLE_RUN => SystemStarting);
// Logged by the system controller's constructor, before its logging handoff.
oracle_level!(Info @ super::python_logger::SYSTEM_CONTROLLER => EndConversationOnTruncationEnabled);
oracle_level!(Warning @ super::python_logger::SYSTEM_CONTROLLER => IgnoreEosWithEndConversationOnTruncation);
oracle_level!(Warning @ super::python_logger::CLI_UTILS => OslWithoutIgnoreEos, AccuracyWithoutTemperature);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::oracle_log::{OracleLevel, OracleLogEvent};

    #[test]
    fn dashboard_fallback_is_a_post_handoff_warning() {
        let warning = DashboardUnavailable {
            error: "terminal unavailable".to_owned(),
        };
        assert_eq!(warning.level(), OracleLevel::Warning);
        assert_eq!(warning.bootstrap_logger(), None);
        assert_eq!(
            warning.to_string(),
            "could not start the dashboard; showing standard progress instead error=terminal unavailable"
        );
    }

    #[test]
    fn system_lines_match_the_oracle() {
        assert_eq!(SystemStarting.to_string(), "Starting AIPerf System");
        assert_eq!(SystemStarting.level(), OracleLevel::Info);
        assert_eq!(SystemProfiling.to_string(), "AIPerf System is PROFILING");
        assert_eq!(SystemProfiling.level(), OracleLevel::Info);
        assert_eq!(
            SystemConfiguring.to_string(),
            "AIPerf System is CONFIGURING"
        );
        assert_eq!(SystemConfigured.to_string(), "AIPerf System is CONFIGURED");
        assert_eq!(
            SystemStateChanged {
                previous: SystemStage::Configuring,
                current: SystemStage::Ready,
            }
            .to_string(),
            "System state: configuring -> ready"
        );
        assert_eq!(
            RecordsProcessing.to_string(),
            "Received all records, processing now..."
        );
        assert_eq!(
            RecordsFinalized.to_string(),
            "Record result processing completed"
        );
        assert_eq!(
            AllResultsReceived.to_string(),
            "All results received, initiating shutdown"
        );
        assert_eq!(
            NativeResourcesConfigured { seconds: 1.234 }.to_string(),
            "Native execution resources configured in 1.23 seconds"
        );
        // The oracle's concatenated warning, verbatim.
        assert_eq!(
            OslWithoutIgnoreEos.to_string(),
            "Using --osl without ignore_eos or min_tokens in --extra-inputs. Output sequence \
             length cannot be guaranteed unless the server honors these parameters. Consider: \
             --extra-inputs ignore_eos:true (generate until max_tokens) or --extra-inputs \
             min_tokens:<value> (set minimum output length)."
        );
        assert_eq!(OslWithoutIgnoreEos.level(), OracleLevel::Warning);
        assert_eq!(
            EndConversationOnTruncationEnabled {
                source: "default for speed_bench_qualitative".to_owned(),
            }
            .to_string(),
            "end_conversation_on_truncation enabled (default for speed_bench_qualitative): a \
             conversation ends after any turn truncated by the output-token cap, and its \
             remaining turns are skipped"
        );
        assert_eq!(
            IgnoreEosWithEndConversationOnTruncation.to_string(),
            "ignore_eos is set while end_conversation_on_truncation is enabled: every turn will \
             run to the output-token cap, so every multi-turn conversation ends after its first \
             turn. Drop ignore_eos or pass --no-end-conversation-on-truncation."
        );
        assert_eq!(
            IgnoreEosWithEndConversationOnTruncation.level(),
            OracleLevel::Warning
        );
        // The oracle's concatenated accuracy-temperature warning, verbatim.
        assert_eq!(
            AccuracyWithoutTemperature.to_string(),
            "Running accuracy benchmark without temperature=0 in --extra-inputs. Most LLM \
             servers default to temperature=1.0, introducing random sampling and run-to-run \
             variance. For reproducible results matching lighteval, add: --extra-inputs \
             '{\"temperature\": 0}'"
        );
        assert_eq!(AccuracyWithoutTemperature.level(), OracleLevel::Warning);
    }
}
