// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The run-clock gate and the records-plane per-call timing join shared by
//! the export projections.
//!
//! Two consumers share this seam. The ATIF projection ([`super::atif`])
//! stamps step instants, so it needs the run clock's domain *and* its UTC
//! anchor (the pairing that projects a trajectory `at_ns` onto UTC). It reads
//! the persisted `trial.json` `clock` member
//! ([`crate::model::wire::trial::clock::TrialClock`]) through [`persisted_clock`], which keeps
//! the two facts separate — the domain is the authority. An anchor's
//! presence never proves a real clock (a virtual clock can carry an anchor
//! built from an authored epoch), and a real clock may carry none when its
//! run-open capture never met the uncertainty budget.
//!
//! [`read_records_call_timing`] is the one bounded, no-follow
//! `records.jsonl` read both exports use for per-call timing, joined to a
//! trajectory's completed model calls by `metadata.x_request_id` (the
//! records row's identity) matching `event.model_call_completed.record_uuid`
//! (the trajectory's link to it). A duplicated join id refuses the read: the
//! capture plane mints one uuid per request, so a duplicate means a corrupt
//! log. The reusable boundary is the gate and this bounded join;
//! [`RecordCallTiming`]'s scalar set is the ATIF projection's three per-call
//! metrics — a consumer needing a wider vocabulary extends it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::model::wire::trial::clock::TrialClock;

/// The `records.jsonl` read budget for the per-call timing join: bounded and
/// no-follow like the trajectory read beside it. A trial's rows carry no
/// inlined payload bodies, so 64 MiB is generous headroom over the few KiB
/// per model call a valid run writes — a cap trip means the log is outside
/// the projection, not that the budget binds honest work.
pub(crate) const MAX_TRIAL_RECORDS_BYTES: u64 = 64 * 1024 * 1024;
/// One `records.jsonl` row never exceeds this: the eval writer's rows carry
/// metadata, metrics and error labels only (trace payloads are never inlined
/// on this plane).
const MAX_TRIAL_RECORD_LINE_BYTES: usize = 1024 * 1024;

/// The trial's persisted run-clock identity, read back from
/// `trial.json`'s `clock` member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PersistedClock {
    /// No `clock` member: the trial predates clock persistence. Consumers
    /// reproduce the pre-persistence posture exactly (the ATIF export writes
    /// the frozen pre-gate inventory and no timestamps, byte-identical to
    /// the pre-change output).
    Unrecorded,
    /// A well-formed member: the recorded domain (the authority) and the UTC
    /// anchor captured at run open, when one exists.
    Recorded(TrialClock),
    /// A present member that does not decode or fails anchor validation:
    /// fail closed, never inferred.
    Malformed,
}

/// Read the persisted clock member off a parsed `trial.json` document.
/// Both writer shapes (the single-worker seed document and the suite's
/// `aiperf.eval.trial/1`) carry it at the top level.
pub(crate) fn persisted_clock(trial: &Value) -> PersistedClock {
    let Some(member) = trial.get("clock") else {
        return PersistedClock::Unrecorded;
    };
    let Ok(clock) = serde_json::from_value::<TrialClock>(member.clone()) else {
        return PersistedClock::Malformed;
    };
    // The writer validates the anchor on capture; the reader re-validates so
    // a hand-edited or truncated anchor (a negative uncertainty, a pre-epoch
    // instant) can never open the gate.
    if clock.validate().is_err() {
        return PersistedClock::Malformed;
    }
    PersistedClock::Recorded(clock)
}

/// A `{value, unit}` scalar passed through from the records plane,
/// unreinterpreted (the records plane remains the per-call timing
/// authority).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RecordMetricScalar {
    /// The recorded value in `unit`.
    pub value: f64,
    /// The records plane's unit label.
    pub unit: String,
}

/// One records row's per-call timing scalars. Each member is present exactly
/// when the row measured it; absent measurements stay absent and are never
/// zero-filled.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RecordCallTiming {
    /// `metrics.time_to_first_token`, when measured.
    pub time_to_first_token: Option<RecordMetricScalar>,
    /// `metrics.inter_token_latency`, when measured.
    pub inter_token_latency: Option<RecordMetricScalar>,
    /// `metrics.request_latency`, when measured.
    pub request_latency: Option<RecordMetricScalar>,
}

impl RecordCallTiming {
    /// Whether the row measured any of the three per-call scalars.
    pub(crate) fn is_empty(&self) -> bool {
        self.time_to_first_token.is_none()
            && self.inter_token_latency.is_none()
            && self.request_latency.is_none()
    }
}

/// Why the records-plane timing read failed. The consumer maps these onto
/// its own error vocabulary: an over-budget log is valid-but-outside the
/// projection, while an unreadable or malformed one is a corrupt run
/// directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RecordsTimingError {
    /// The read failed at the OS boundary (other than the file being
    /// absent, which is [`RecordsCallTiming::Absent`]).
    Io(PathBuf, std::io::ErrorKind),
    /// The log exceeds [`MAX_TRIAL_RECORDS_BYTES`].
    OverBudget,
    /// A row is not the writer's shape: not canonical JSON, no
    /// `metadata.x_request_id` string, a present per-call timing metric that
    /// is not a `{value, unit}` number/string pair, or a duplicated
    /// `x_request_id` (the capture plane mints one uuid per request).
    MalformedRow,
}

/// The read's outcome. An absent `records.jsonl` is not an error: every join
/// simply misses, and callers that only stamp trajectory anchors proceed.
#[derive(Debug, PartialEq)]
pub(crate) enum RecordsCallTiming {
    /// No `records.jsonl` exists for the trial.
    Absent,
    /// Per-call timing by `metadata.x_request_id`. A duplicated id refuses
    /// the read as [`RecordsTimingError::MalformedRow`] — the capture plane
    /// mints one uuid per request, so a duplicate means a corrupt log.
    Present(BTreeMap<String, RecordCallTiming>),
}

/// One present per-call timing metric as its `{value, unit}` pair.
fn read_scalar(
    row_metrics: &Value,
    tag: &str,
) -> Result<Option<RecordMetricScalar>, RecordsTimingError> {
    let Some(member) = row_metrics.get(tag) else {
        return Ok(None);
    };
    let value = member
        .get("value")
        .and_then(Value::as_f64)
        .ok_or(RecordsTimingError::MalformedRow)?;
    let unit = member
        .get("unit")
        .and_then(Value::as_str)
        .ok_or(RecordsTimingError::MalformedRow)?;
    Ok(Some(RecordMetricScalar {
        value,
        unit: unit.to_owned(),
    }))
}

/// Read the trial's `records.jsonl` (bounded, no-follow) into the per-call
/// timing join table.
pub(crate) fn read_records_call_timing(
    trial_dir: &Path,
) -> Result<RecordsCallTiming, RecordsTimingError> {
    read_records_call_timing_within(
        trial_dir,
        MAX_TRIAL_RECORDS_BYTES,
        MAX_TRIAL_RECORD_LINE_BYTES,
    )
}

/// The bounded read with its caps explicit, so tests exercise the budget
/// trips without writing 64 MiB fixtures.
fn read_records_call_timing_within(
    trial_dir: &Path,
    max_bytes: u64,
    max_line_bytes: usize,
) -> Result<RecordsCallTiming, RecordsTimingError> {
    let path = trial_dir.join("records.jsonl");
    let bytes =
        match super::read_bounded(&path, max_bytes, RecordsTimingError::OverBudget, |kind| {
            RecordsTimingError::Io(path.clone(), kind)
        }) {
            Ok(bytes) => bytes,
            Err(RecordsTimingError::Io(_, std::io::ErrorKind::NotFound)) => {
                return Ok(RecordsCallTiming::Absent);
            }
            Err(error) => return Err(error),
        };
    let mut rows = BTreeMap::new();
    for line in bytes.split(|byte| *byte == b'\n') {
        if line.is_empty() {
            continue;
        }
        if line.len() > max_line_bytes {
            return Err(RecordsTimingError::MalformedRow);
        }
        let row: Value =
            serde_json::from_slice(line).map_err(|_| RecordsTimingError::MalformedRow)?;
        let id = row
            .get("metadata")
            .and_then(|metadata| metadata.get("x_request_id"))
            .and_then(Value::as_str)
            .ok_or(RecordsTimingError::MalformedRow)?;
        let metrics = row.get("metrics").cloned().unwrap_or(Value::Null);
        let timing = RecordCallTiming {
            time_to_first_token: read_scalar(&metrics, "time_to_first_token")?,
            inter_token_latency: read_scalar(&metrics, "inter_token_latency")?,
            request_latency: read_scalar(&metrics, "request_latency")?,
        };
        if rows.insert(id.to_owned(), timing).is_some() {
            // One uuid per request: a duplicated id is a corrupt log, not a
            // first-wins join.
            return Err(RecordsTimingError::MalformedRow);
        }
    }
    Ok(RecordsCallTiming::Present(rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::trial::clock::TrialClockDomain;

    fn anchor() -> aiperf_core::clock::UtcMonotonicAnchor {
        aiperf_core::clock::UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 500)
            .expect("valid anchor")
    }

    /// The persisted-clock read: the member's absence, both domains, an
    /// anchor that fails validation, and an undecodable member each land in
    /// their own arm, and the domain never comes from the anchor's presence.
    #[test]
    fn persisted_clock_reads_the_member_fail_closed() {
        assert_eq!(
            persisted_clock(&serde_json::json!({"task_id": "t"})),
            PersistedClock::Unrecorded
        );
        let real = persisted_clock(&serde_json::json!({
            "clock": {
                "domain": "real",
                "utc_anchor": { "utc_ns": 1_700_000_000_000_000_000_i64, "monotonic_ns": 0, "uncertainty_ns": 500 }
            }
        }));
        match real {
            PersistedClock::Recorded(clock) => {
                assert_eq!(clock.domain, TrialClockDomain::Real);
                assert_eq!(clock.utc_anchor, Some(anchor()));
            }
            other => panic!("expected the recorded arm: {other:?}"),
        }

        // A virtual domain carrying an authored-epoch anchor reads as
        // virtual-with-anchor: the anchor never flips the domain.
        let virtual_anchored = persisted_clock(&serde_json::json!({
            "clock": {
                "domain": "virtual",
                "utc_anchor": { "utc_ns": 1_700_000_000_000_000_000_i64, "monotonic_ns": 0, "uncertainty_ns": 0 }
            }
        }));
        match virtual_anchored {
            PersistedClock::Recorded(clock) => {
                assert_eq!(clock.domain, TrialClockDomain::Virtual);
                assert!(clock.utc_anchor.is_some());
            }
            other => panic!("expected the recorded arm: {other:?}"),
        }

        // A pre-epoch anchor and an unknown domain both fail closed.
        for member in [
            serde_json::json!({ "domain": "real", "utc_anchor": { "utc_ns": -1, "monotonic_ns": 0, "uncertainty_ns": 0 } }),
            serde_json::json!({ "domain": "sidereal" }),
            serde_json::json!({ "domain": "real", "utc_anchor": { "utc_ns": 0, "monotonic_ns": 0, "uncertainty_ns": -1 } }),
            serde_json::json!("real"),
        ] {
            assert_eq!(
                persisted_clock(&serde_json::json!({ "clock": member })),
                PersistedClock::Malformed,
                "{member}"
            );
        }
    }

    /// The records read: an absent file is Absent (not an error), rows join
    /// by id with present members only, and a duplicated id refuses the read
    /// (one uuid per request — a duplicate is a corrupt log).
    #[test]
    fn records_read_joins_present_members_and_refuses_a_duplicate() {
        let root = tempfile::tempdir().expect("temporary directory");
        assert!(matches!(
            read_records_call_timing(root.path()).expect("an absent file reads"),
            RecordsCallTiming::Absent
        ));

        let mut body = Vec::new();
        for row in [
            serde_json::json!({
                "metadata": { "x_request_id": "a" },
                "metrics": { "time_to_first_token": { "value": 3.0, "unit": "ms" } },
                "error": null
            }),
            // No timing members at all: the row joins with every arm absent.
            serde_json::json!({ "metadata": { "x_request_id": "b" }, "metrics": {}, "error": null }),
        ] {
            serde_json::to_writer(&mut body, &row).expect("row serializes");
            body.push(b'\n');
        }
        std::fs::write(root.path().join("records.jsonl"), &body).expect("write records");
        let RecordsCallTiming::Present(rows) =
            read_records_call_timing(root.path()).expect("rows read")
        else {
            panic!("expected the present arm");
        };
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows["a"].time_to_first_token,
            Some(RecordMetricScalar {
                value: 3.0,
                unit: "ms".to_owned()
            }),
        );
        assert!(rows["a"].inter_token_latency.is_none() && rows["a"].request_latency.is_none());
        assert!(rows["b"].is_empty());

        // A duplicated x_request_id refuses the read rather than letting one
        // row's timing stand in for two requests'.
        let mut duplicated = body;
        serde_json::to_writer(
            &mut duplicated,
            &serde_json::json!({
                "metadata": { "x_request_id": "a" },
                "metrics": { "time_to_first_token": { "value": 9.0, "unit": "ms" } }
            }),
        )
        .expect("row serializes");
        duplicated.push(b'\n');
        std::fs::write(root.path().join("records.jsonl"), &duplicated).expect("write records");
        assert_eq!(
            read_records_call_timing(root.path()),
            Err(RecordsTimingError::MalformedRow),
            "a duplicated id refuses the read"
        );
    }

    /// The failure arms: an over-budget log, an over-long line, and each
    /// malformed-row shape classify distinctly; a directory at the path is an
    /// Io failure, not Absent.
    #[test]
    fn records_read_classifies_its_failure_arms() {
        let root = tempfile::tempdir().expect("temporary directory");
        let path = root.path().join("records.jsonl");

        // Over the byte budget.
        std::fs::write(&path, b"0123456789").expect("write");
        assert_eq!(
            read_records_call_timing_within(root.path(), 9, 1024),
            Err(RecordsTimingError::OverBudget)
        );

        // Over the line budget (the file fits its byte cap).
        assert_eq!(
            read_records_call_timing_within(root.path(), 1024, 9),
            Err(RecordsTimingError::MalformedRow)
        );

        // Malformed rows: not JSON; no x_request_id string; a present metric
        // that is not a {value, unit} pair.
        for content in [
            &b"not json\n"[..],
            br#"{"metadata": {}}"#.as_slice(),
            br#"{"metadata": {"x_request_id": "a"}, "metrics": {"request_latency": 3.0}}"#
                .as_slice(),
        ] {
            std::fs::write(&path, content).expect("write");
            assert_eq!(
                read_records_call_timing(root.path()),
                Err(RecordsTimingError::MalformedRow),
                "{}",
                String::from_utf8_lossy(content)
            );
        }

        // A directory at the path is an OS-level failure, never Absent.
        std::fs::remove_file(&path).expect("remove");
        std::fs::create_dir(&path).expect("mkdir");
        assert!(matches!(
            read_records_call_timing(root.path()),
            Err(RecordsTimingError::Io(failed, _)) if failed == path
        ));
    }
}
