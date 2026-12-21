// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle dataset-manager lines.

use std::fmt;
use std::path::Path;

use super::oracle_level;

/// The configured corpus summary.
pub struct DatasetConfigured<'a> {
    /// The corpus sampling strategy's wire name.
    pub sampling_strategy: &'a str,
    /// Unique conversations in the corpus.
    pub conversations: usize,
    /// Turns across those conversations.
    pub turns: usize,
}

impl fmt::Display for DatasetConfigured<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "sampling strategy: {}, unique conversations: {}, unique turn count: {}",
            self.sampling_strategy, self.conversations, self.turns
        )
    }
}

/// `Generating inputs.json file at {path}`.
pub struct InputsJsonGenerating<'a> {
    /// The absolute `inputs.json` path.
    pub path: &'a Path,
}

impl fmt::Display for InputsJsonGenerating<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Generating inputs.json file at {}", self.path.display())
    }
}

/// `inputs.json file generated in {s:.2} seconds`.
pub struct InputsJsonGenerated {
    /// Seconds the write took.
    pub seconds: f64,
}

impl fmt::Display for InputsJsonGenerated {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "inputs.json file generated in {:.2} seconds",
            self.seconds
        )
    }
}

/// Native dataset loading begins.
pub struct DatasetPreparing;

impl fmt::Display for DatasetPreparing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Configuring native dataset")
    }
}

/// Source loading and validation succeeded; resident binding follows separately.
pub struct DatasetLoaded {
    /// Setup seconds measured by the clock-owned monotonic anchor.
    pub seconds: f64,
}

impl fmt::Display for DatasetLoaded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Native dataset loaded in {:.2} seconds", self.seconds)
    }
}

/// Exact native dataset load duration, in nanoseconds.
///
/// Native-only companion to [`DatasetLoaded`], emitted immediately after it
/// from the same measured value. [`DatasetLoaded`] renders the oracle's
/// `{:.2} seconds` convention and must stay byte-identical, but that
/// formatting quantises the duration to 10 ms: a receipt computed from it
/// cannot resolve an effect smaller than 0.01 s, and rounding erases the sign
/// of a per-pair delta below 10 ms.
///
/// Quantisation to 10 ms widens the confidence interval of any delta read from
/// the `{:.2}` line and can report a real sub-10 ms effect as exactly 0.0 s;
/// the nanosecond field resolves it.
///
/// The value is already measured in nanoseconds for [`DatasetLoaded`]; this
/// line publishes it without the seconds rounding, so a receipt can read full
/// resolution from stdout without enabling `AIPERF_DATASET_TIMING`, which is
/// documented as off for a run whose numbers are reported.
pub struct DatasetLoadedNanos {
    /// Exact load duration in nanoseconds from the clock-owned monotonic anchor.
    pub nanos: u64,
}

impl fmt::Display for DatasetLoadedNanos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Native dataset load duration dataset_load_ns={}",
            self.nanos
        )
    }
}

/// Resident endpoint/body-plan storage preparation begins.
/// This is the native backing-store equivalent, not a Python mmap operation.
pub struct ResidentDatasetPreparing;

impl fmt::Display for ResidentDatasetPreparing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Preparing native resident dataset backing store")
    }
}

/// Immutable resident storage and endpoint bindings have been published.
pub struct ResidentDatasetReady;

impl fmt::Display for ResidentDatasetReady {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Native resident dataset backing store ready")
    }
}

/// The oracle's MT-Bench converted/skipped line for the composed input rows.
pub struct MtBenchRowsConverted {
    /// Conversations retained from those rows.
    pub converted: usize,
    /// Input rows without a usable prompt.
    pub skipped: usize,
}

impl fmt::Display for MtBenchRowsConverted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Converted {} MT-Bench rows (skipped {})",
            self.converted, self.skipped
        )
    }
}

/// The oracle's SpecBench converted/skipped line for the composed input rows.
pub struct SpecBenchRowsConverted {
    /// Conversations retained from those rows.
    pub converted: usize,
    /// Input rows without a usable selected turn.
    pub skipped: usize,
}

impl fmt::Display for SpecBenchRowsConverted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Converted {} rows (skipped {} empty)",
            self.converted, self.skipped
        )
    }
}

/// Native scope companion; never presented as an oracle corpus-total line.
pub struct PromptListDecodedPrefix<'a> {
    /// The stable format identifier.
    pub format: &'a str,
}

impl fmt::Display for PromptListDecodedPrefix<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} conversion counts cover the decoded prefix after the row cap \
             (`--num-dataset-entries` / `max_conversations`); they equal full-corpus \
             totals only when the corpus fits within the cap",
            self.format
        )
    }
}

/// Default-visible MT-Bench all-skipped warning, verbatim from the oracle.
///
/// The oracle sentence is reproduced byte-for-byte
/// (`mt_bench.py:81-85`); the native decoded-prefix scope is carried by the
/// separate [`PromptListDecodedPrefix`] companion line rather than appended
/// here.
pub struct MtBenchAllRowsSkipped {
    /// Rows dropped from the decoded prefix.
    pub skipped: usize,
}

impl fmt::Display for MtBenchAllRowsSkipped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "All {} rows skipped - no conversations loaded. Check that 'prompt' holds \
             non-empty prompt lists.",
            self.skipped
        )
    }
}

oracle_level!(Warning: MtBenchAllRowsSkipped);
oracle_level!(Debug: MtBenchRowsConverted, SpecBenchRowsConverted, PromptListDecodedPrefix<'_>);

oracle_level!(Info:
    DatasetPreparing,
    DatasetLoaded,
    DatasetLoadedNanos,
    ResidentDatasetPreparing,
    ResidentDatasetReady,
    DatasetConfigured<'_>,
    InputsJsonGenerating<'_>,
    InputsJsonGenerated,
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::oracle_log::{OracleLevel, OracleLogEvent};

    #[test]
    fn prompt_list_conversion_lines_own_the_oracle_debug_level_and_prefix_scope() {
        let mt = MtBenchRowsConverted {
            converted: 1,
            skipped: 2,
        };
        let spec = SpecBenchRowsConverted {
            converted: 1,
            skipped: 2,
        };
        assert_eq!(mt.to_string(), "Converted 1 MT-Bench rows (skipped 2)");
        assert_eq!(spec.to_string(), "Converted 1 rows (skipped 2 empty)");
        assert_eq!(mt.level(), OracleLevel::Debug);
        assert_eq!(spec.level(), OracleLevel::Debug);
        let warning = MtBenchAllRowsSkipped { skipped: 2 };
        assert_eq!(warning.level(), OracleLevel::Warning);
        assert_eq!(
            warning.to_string(),
            "All 2 rows skipped - no conversations loaded. Check that 'prompt' holds \
             non-empty prompt lists."
        );
        let scope = PromptListDecodedPrefix {
            format: "spec_bench",
        };
        assert_eq!(scope.level(), OracleLevel::Debug);
        assert_eq!(
            scope.to_string(),
            "spec_bench conversion counts cover the decoded prefix after the row cap \
             (`--num-dataset-entries` / `max_conversations`); they equal full-corpus \
             totals only when the corpus fits within the cap"
        );
    }

    #[test]
    fn dataset_lines_match_the_oracle() {
        let configured = DatasetConfigured {
            sampling_strategy: "sequential",
            conversations: 40,
            turns: 40,
        };
        assert_eq!(
            configured.to_string(),
            "sampling strategy: sequential, unique conversations: 40, unique turn count: 40"
        );
        assert_eq!(configured.level(), OracleLevel::Info);
        assert_eq!(
            InputsJsonGenerating {
                path: Path::new("/runs/a/inputs.json")
            }
            .to_string(),
            "Generating inputs.json file at /runs/a/inputs.json"
        );
        let generated = InputsJsonGenerated { seconds: 0.016 };
        assert_eq!(
            generated.to_string(),
            "inputs.json file generated in 0.02 seconds"
        );
        assert_eq!(generated.level(), OracleLevel::Info);
    }

    /// The oracle-compatible line stays byte-identical while the companion
    /// line carries the same measurement at full resolution.
    ///
    /// 8_213_456 ns renders as `0.01` seconds on the quantised line — the
    /// 10 ms resolution that erased the sign of sub-10 ms per-pair deltas —
    /// and exactly `8213456` on the nanoseconds line.
    #[test]
    fn dataset_loaded_keeps_the_quantised_line_and_publishes_exact_nanoseconds() {
        let nanos = 8_213_456_u64;
        assert_eq!(
            DatasetLoaded {
                seconds: nanos as f64 / 1_000_000_000.0,
            }
            .to_string(),
            "Native dataset loaded in 0.01 seconds"
        );
        let exact = DatasetLoadedNanos { nanos };
        assert_eq!(
            exact.to_string(),
            "Native dataset load duration dataset_load_ns=8213456"
        );
        assert_eq!(exact.level(), OracleLevel::Info);
        // The quantised line cannot distinguish two loads 1.5 ms apart inside
        // the same 10 ms bucket; the nanoseconds line can.
        let other = 9_713_456_u64;
        assert_eq!(
            DatasetLoaded {
                seconds: nanos as f64 / 1_000_000_000.0,
            }
            .to_string(),
            DatasetLoaded {
                seconds: other as f64 / 1_000_000_000.0,
            }
            .to_string()
        );
        assert_ne!(
            DatasetLoadedNanos { nanos }.to_string(),
            DatasetLoadedNanos { nanos: other }.to_string()
        );
    }
}
