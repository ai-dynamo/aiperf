// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How one request terminated.
//!
//! Classified once and matched exhaustively, so a new terminal state breaks
//! every consumer instead of being silently absorbed by whichever half of an
//! ad-hoc `errored`/`canceled` predicate each one happened to test.

use serde::{Deserialize, Serialize};

/// Fallback for an unsuccessful request without retained failure details.
/// Missing details establish neither the failure stage nor transport absence;
/// local record artifacts and distributed summaries share this wording.
pub const GENERIC_REQUEST_FAILURE_MESSAGE: &str = "request failed without retained failure details";

/// The terminal state of one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// Terminated normally having carried content.
    Complete,
    /// Terminated normally at the transport but carried no content at all --
    /// an HTTP 200 with an empty stream. Counts as an error, not a success.
    /// A one-token priming request is exempt: see `RecordIngest::answered`.
    Empty,
    /// Terminated normally but produced fewer output tokens than requested.
    Truncated,
    /// Terminated in an error.
    Failed,
    /// Cancelled by policy before it could terminate.
    Canceled,
}

impl Outcome {
    /// Whether this request contributes to the success-derived metrics.
    ///
    /// This is the eligibility matrix for both count and record-metric gates:
    /// Complete/Truncated succeed; Empty/Failed/Canceled contribute to errors.
    #[inline]
    pub const fn is_success(self) -> bool {
        match self {
            Self::Complete | Self::Truncated => true,
            Self::Empty | Self::Failed | Self::Canceled => false,
        }
    }

    /// Whether this request failed to deliver what was asked of it, for any
    /// reason.
    ///
    /// This is what the `adj_*` bands inflate against, and it counts
    /// cancellations: a cancelled request delivered no less than a failed one.
    #[inline]
    pub const fn is_unsuccessful(self) -> bool {
        !self.is_success()
    }
}

impl Outcome {
    /// Classify a record before it reaches the store.
    ///
    /// Agrees with `ColumnStore::outcome` on the same record; the store reads
    /// its own columns because a merged partition has no `RecordIngest`. The
    /// two are held together by
    /// `store::tests::outcome_matches_record_classification_for_every_terminal_state`.
    pub fn of_record(record: &crate::model::metrics::ingest::RecordIngest) -> Self {
        if record.canceled {
            return Self::Canceled;
        }
        if record.errored {
            return Self::Failed;
        }
        if !record.has_valid_timestamps() {
            return Self::Failed;
        }
        let produced = record.tokens.output_sequence_length();
        if !record.answered() {
            return Self::Empty;
        }
        if let (Some(requested), Some(produced)) = (record.tokens.requested_output, produced)
            && produced > 0
            && produced < requested
        {
            return Self::Truncated;
        }
        Self::Complete
    }
}

#[cfg(test)]
mod tests {
    use super::Outcome;
    use crate::model::metrics::ingest::RecordIngest;
    use crate::model::metrics::window::Phase;

    fn record() -> RecordIngest {
        let mut record = RecordIngest::minimal(0, 100, Phase::Profiling);
        record.first_token_ns = Some(10);
        record.tokens.output = Some(4);
        record
    }

    // A cancelled request delivered nothing, so it is not a success -- an
    // `errored`-only predicate under-inflates the `adj_*` bands.
    #[test]
    fn cancellation_is_unsuccessful_like_an_error() {
        let mut canceled = record();
        canceled.canceled = true;
        assert_eq!(Outcome::of_record(&canceled), Outcome::Canceled);
        assert!(Outcome::of_record(&canceled).is_unsuccessful());

        let mut errored = record();
        errored.errored = true;
        assert_eq!(Outcome::of_record(&errored), Outcome::Failed);
        assert!(Outcome::of_record(&errored).is_unsuccessful());
    }

    // Cancellation is checked before error: a request cancelled mid-flight may
    // also carry an error, and reporting it as a failure would attribute a
    // client decision to the server.
    #[test]
    fn cancellation_outranks_a_concurrent_error() {
        let mut both = record();
        both.errored = true;
        both.canceled = true;
        assert_eq!(Outcome::of_record(&both), Outcome::Canceled);
    }

    #[test]
    fn an_empty_response_is_classified_as_unsuccessful() {
        let mut empty = record();
        empty.first_token_ns = None;
        empty.tokens.output = None;
        assert_eq!(Outcome::of_record(&empty), Outcome::Empty);
        assert!(Outcome::of_record(&empty).is_unsuccessful());
    }

    #[test]
    fn usage_without_content_is_empty() {
        let mut empty = record();
        empty.first_token_ns = None;
        empty.tokens.output = Some(5);
        assert_eq!(Outcome::of_record(&empty), Outcome::Empty);
        assert!(Outcome::of_record(&empty).is_unsuccessful());
    }

    /// Oracle `ParsedResponseRecord.valid`: a priming request asked for one
    /// token, which a reasoning parser may hold back, so no content is still
    /// an answer. Errors and cancellations keep their own classes.
    #[test]
    fn contentless_reply_to_one_token_request_is_complete() {
        let mut primer = record();
        primer.first_token_ns = None;
        primer.tokens.output = None;
        primer.asked_for_one_token = true;
        assert_eq!(Outcome::of_record(&primer), Outcome::Complete);
        assert!(primer.answered());

        let mut failed = primer.clone();
        failed.errored = true;
        assert_eq!(Outcome::of_record(&failed), Outcome::Failed);
        let mut canceled = primer;
        canceled.canceled = true;
        assert_eq!(Outcome::of_record(&canceled), Outcome::Canceled);
    }

    #[test]
    fn non_token_content_is_not_empty() {
        let mut record = record();
        record.first_token_ns = None;
        record.tokens.output = None;
        record.last_content_ns = Some(90);
        assert_eq!(Outcome::of_record(&record), Outcome::Complete);
        assert!(Outcome::of_record(&record).is_success());
    }

    #[test]
    fn non_token_content_with_zero_output_is_complete() {
        let mut record = record();
        record.first_token_ns = None;
        record.last_content_ns = Some(90);
        record.tokens.output = Some(0);
        record.tokens.requested_output = Some(4);
        assert_eq!(Outcome::of_record(&record), Outcome::Complete);
    }

    #[test]
    fn falling_short_of_the_requested_length_is_truncated() {
        let mut short = record();
        short.tokens.requested_output = Some(16);
        assert_eq!(Outcome::of_record(&short), Outcome::Truncated);
        assert!(Outcome::of_record(&short).is_success());

        let mut full = record();
        full.tokens.requested_output = Some(4);
        assert_eq!(Outcome::of_record(&full), Outcome::Complete);
    }
}
