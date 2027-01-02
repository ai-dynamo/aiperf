// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle records-manager, per-record metric, and exporter lines.

use std::fmt;
use std::path::Path;

use super::oracle_level;
use crate::fsio::number_format::comma_u64;

/// `Sent N requests. Waiting for all to complete...`, at profiling sending
/// completion.
pub struct RequestsSent {
    /// Final requests sent by the profiling phase.
    pub sent: u64,
}

impl fmt::Display for RequestsSent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Sent {} requests. Waiting for all to complete...",
            comma_u64(self.sent)
        )
    }
}

/// The profiling completion notice.
pub struct RequestsCompleted {
    /// Records processed so far.
    pub processed: u64,
    /// Final requests completed by the profiling phase.
    pub completed: u64,
}

impl fmt::Display for RequestsCompleted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "All requests have completed, please wait for the results to be processed \
             (currently {} of {} records processed)...",
            comma_u64(self.processed),
            comma_u64(self.completed),
        )
    }
}

/// The profiling record tally.
pub struct RecordsProcessed {
    /// Successful request records.
    pub valid: u64,
    /// Error request records.
    pub errors: u64,
}

impl fmt::Display for RecordsProcessed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Processed {} valid requests and {} errors ({} total).",
            self.valid,
            self.errors,
            self.valid.saturating_add(self.errors)
        )
    }
}

/// `Processing records results...`.
pub struct ProcessingRecordsResults;

impl fmt::Display for ProcessingRecordsResults {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Processing records results...")
    }
}

/// `Exporting all records`.
pub struct ExportingAllRecords;

impl fmt::Display for ExportingAllRecords {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Exporting all records")
    }
}

/// `Exporting console data`.
pub struct ExportingConsoleData;

impl fmt::Display for ExportingConsoleData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Exporting console data")
    }
}

/// `Record metrics export enabled: {path}`.
pub struct RecordExportEnabled<'a> {
    /// The absolute per-record export path.
    pub path: &'a Path,
}

impl fmt::Display for RecordExportEnabled<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Record metrics export enabled: {}", self.path.display())
    }
}

/// The per-record OSL mismatch warning: whole token counts and
/// the signed percentage at one decimal (Python `{:.1f}`, which Rust's
/// `{:.1}` matches, ties included).
pub struct OslMismatch {
    /// Output tokens produced.
    pub actual: f64,
    /// Output tokens requested.
    pub requested: f64,
    /// Signed difference as a percentage of `requested`.
    pub diff_pct: f64,
}

impl fmt::Display for OslMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "OSL mismatch: got {} tokens (requested {}, diff {:.1}%)",
            self.actual, self.requested, self.diff_pct
        )
    }
}

oracle_level!(Info:
    RequestsSent,
    RecordsProcessed,
    ProcessingRecordsResults,
    ExportingAllRecords,
    ExportingConsoleData,
    RecordExportEnabled<'_>,
);
oracle_level!(Notice: RequestsCompleted);
oracle_level!(Warning: OslMismatch);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::oracle_log::{OracleLevel, OracleLogEvent};

    #[test]
    fn records_manager_lines_match_the_oracle() {
        let sent = RequestsSent { sent: 1_040 };
        assert_eq!(
            sent.to_string(),
            "Sent 1,040 requests. Waiting for all to complete..."
        );
        assert_eq!(sent.level(), OracleLevel::Info);
        let completed = RequestsCompleted {
            processed: 40,
            completed: 40,
        };
        assert_eq!(
            completed.to_string(),
            "All requests have completed, please wait for the results to be processed \
             (currently 40 of 40 records processed)..."
        );
        assert_eq!(completed.level(), OracleLevel::Notice);
        // The oracle tally interpolates without grouping.
        let tally = RecordsProcessed {
            valid: 1_500,
            errors: 2,
        };
        assert_eq!(
            tally.to_string(),
            "Processed 1500 valid requests and 2 errors (1502 total)."
        );
        assert_eq!(
            ProcessingRecordsResults.to_string(),
            "Processing records results..."
        );
        assert_eq!(ExportingAllRecords.to_string(), "Exporting all records");
        assert_eq!(ExportingConsoleData.to_string(), "Exporting console data");
        assert_eq!(
            RecordExportEnabled {
                path: Path::new("/runs/a/profile_export.jsonl")
            }
            .to_string(),
            "Record metrics export enabled: /runs/a/profile_export.jsonl"
        );
    }

    #[test]
    fn osl_mismatch_matches_the_oracle_text() {
        // Expected values from the pinned oracle's console (`f"{diff:.1f}"`),
        // ties included: 30/32 is -6.25% and 37/32 is 15.625%.
        let line = |actual: f64, requested: f64| {
            OslMismatch {
                actual,
                requested,
                diff_pct: (actual - requested) / requested * 100.0,
            }
            .to_string()
        };
        assert_eq!(
            line(30.0, 32.0),
            "OSL mismatch: got 30 tokens (requested 32, diff -6.2%)"
        );
        assert_eq!(
            line(37.0, 32.0),
            "OSL mismatch: got 37 tokens (requested 32, diff 15.6%)"
        );
        assert_eq!(
            line(43.0, 32.0),
            "OSL mismatch: got 43 tokens (requested 32, diff 34.4%)"
        );
        let event = OslMismatch {
            actual: 1.0,
            requested: 2.0,
            diff_pct: -50.0,
        };
        assert_eq!(event.level(), OracleLevel::Warning);
    }
}
