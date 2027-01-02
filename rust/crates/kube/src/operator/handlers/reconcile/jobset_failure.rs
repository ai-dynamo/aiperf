// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! JobSet failure classification and scheduling-message markers.
//!
//! Ports `monitor._classify_jobset_failure` and
//! `monitor._scheduling_issue_is_structural` with their marker lists. The
//! markers and the fatal/non-fatal split are user-visible policy: a
//! controller-side JobSet failure always terminalizes the AIPerfJob, a
//! workers-only failure does not (unless the JobSet cascade has also killed
//! the controller pod — that escalation lives in the engine lane's
//! `_handle_jobset_failed_condition` port, which consumes this classifier).

use serde_json::Value;

/// Scheduler message substrings that keep an `Unschedulable` condition
/// recoverable. Scheduler messages are aggregates across nodes: any capacity
/// signal keeps the issue recoverable even when another node also has a
/// structural mismatch, because the matching node may become available
/// without a spec change.
pub const TRANSIENT_SCHEDULING_MARKERS: [&str; 5] = [
    "insufficient ",
    "too many pods",
    "preemption is not helpful",
    "unbound immediate persistentvolumeclaims",
    "didn't find available persistent volumes",
];

/// Scheduler message substrings that mark an `Unschedulable` condition as
/// requiring a spec or cluster change.
pub const STRUCTURAL_SCHEDULING_MARKERS: [&str; 4] = [
    "didn't match pod's node affinity/selector",
    "did not match pod's node affinity/selector",
    "had untolerated taint",
    "volume node affinity conflict",
];

/// Return whether an `Unschedulable` message requires a spec/cluster change.
///
/// Mirrors `monitor._scheduling_issue_is_structural`: the message is
/// normalized with Unicode lowercase (Python `str.casefold()`; the markers
/// are pure ASCII, so the two can only diverge on non-ASCII scheduler
/// messages that contain no marker either way), and a transient marker wins
/// over a structural one.
#[must_use]
pub fn scheduling_issue_is_structural(message: &str) -> bool {
    let normalized = message.to_lowercase();
    if TRANSIENT_SCHEDULING_MARKERS
        .iter()
        .any(|marker| normalized.contains(marker))
    {
        return false;
    }
    STRUCTURAL_SCHEDULING_MARKERS
        .iter()
        .any(|marker| normalized.contains(marker))
}

/// The failing side of a JobSet, named as in `status.replicatedJobsStatus`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JobSetFailureSide {
    /// The `controller` replicated job reported failed pods.
    Controller,
    /// The `workers` replicated job reported failed pods.
    Workers,
}

impl JobSetFailureSide {
    /// The exact `replicatedJobsStatus[].name` spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Controller => "controller",
            Self::Workers => "workers",
        }
    }
}

/// The `(fatal, scope)` pair returned by `monitor._classify_jobset_failure`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JobSetFailureClassification {
    /// Whether the failure must terminalize the AIPerfJob.
    pub fatal: bool,
    /// Which replicated job failed; `None` when neither reported failures
    /// (still fatal: a `Failed` JobSet condition with no recorded failed pod
    /// is terminalized with the condition's own message).
    pub side: Option<JobSetFailureSide>,
}

/// Classify whether a JobSet failure should fail the benchmark.
///
/// Mirrors `monitor._classify_jobset_failure` over the JobSet's
/// `status.replicatedJobsStatus`: a `failed` count above zero on the
/// `controller` entry is fatal; above zero on `workers` alone is not; no
/// recorded failures is fatal without a scope. A non-list
/// `replicatedJobsStatus` (which would crash the Python original) reads as
/// empty; a non-integer `failed` reads as zero.
#[must_use]
pub fn classify_jobset_failure(jobset_status: &Value) -> JobSetFailureClassification {
    let mut controller_failed = false;
    let mut workers_failed = false;
    if let Some(replicated) = jobset_status
        .get("replicatedJobsStatus")
        .and_then(Value::as_array)
    {
        for entry in replicated {
            // Later duplicate names overwrite earlier ones, matching the
            // Python dict comprehension over the list.
            let failed = entry.get("failed").and_then(Value::as_i64).unwrap_or(0) > 0;
            match entry.get("name").and_then(Value::as_str) {
                Some("controller") => controller_failed = failed,
                Some("workers") => workers_failed = failed,
                _ => {}
            }
        }
    }
    if controller_failed {
        return JobSetFailureClassification {
            fatal: true,
            side: Some(JobSetFailureSide::Controller),
        };
    }
    if workers_failed {
        return JobSetFailureClassification {
            fatal: false,
            side: Some(JobSetFailureSide::Workers),
        };
    }
    JobSetFailureClassification {
        fatal: true,
        side: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn scheduling_markers_classify_transient_before_structural() {
        // Structural alone.
        assert!(scheduling_issue_is_structural(
            "0/5 nodes are available: 1 node(s) had untolerated taint {gpu: true}."
        ));
        assert!(scheduling_issue_is_structural(
            "0/5 nodes didn't match pod's node affinity/selector."
        ));
        assert!(scheduling_issue_is_structural(
            "0/5 nodes did not match pod's node affinity/selector."
        ));
        assert!(scheduling_issue_is_structural(
            "0/1 nodes had volume node affinity conflict."
        ));
        // Case-insensitive.
        assert!(scheduling_issue_is_structural(
            "0/5 NODES HAD UNTOLERATED TAINT {gpu: true}."
        ));
        // Transient alone.
        assert!(!scheduling_issue_is_structural(
            "0/5 nodes are available: 5 Insufficient nvidia.com/gpu."
        ));
        assert!(!scheduling_issue_is_structural("0/5 nodes: Too many pods."));
        assert!(!scheduling_issue_is_structural(
            "0/5 nodes: preemption is not helpful for scheduling."
        ));
        assert!(!scheduling_issue_is_structural(
            "pod has unbound immediate PersistentVolumeClaims."
        ));
        assert!(!scheduling_issue_is_structural(
            "didn't find available persistent volumes to bind."
        ));
        // Transient wins over structural in an aggregate message.
        assert!(!scheduling_issue_is_structural(
            "0/5 nodes: 4 had untolerated taint, 1 Insufficient cpu."
        ));
        // No marker is not structural.
        assert!(!scheduling_issue_is_structural(""));
    }

    #[test]
    fn classify_jobset_failure_scopes_controller_and_workers() {
        let status = |replicated: Value| json!({"replicatedJobsStatus": replicated});
        assert_eq!(
            classify_jobset_failure(&status(json!([
                {"name": "controller", "failed": 1},
                {"name": "workers", "failed": 3},
            ]))),
            JobSetFailureClassification {
                fatal: true,
                side: Some(JobSetFailureSide::Controller),
            }
        );
        assert_eq!(
            classify_jobset_failure(&status(json!([
                {"name": "controller", "failed": 0, "active": 1},
                {"name": "workers", "failed": 2},
            ]))),
            JobSetFailureClassification {
                fatal: false,
                side: Some(JobSetFailureSide::Workers),
            }
        );
        // A Failed condition with no recorded failed pod is fatal without a scope.
        assert_eq!(
            classify_jobset_failure(&status(json!([
                {"name": "controller", "succeeded": 1},
            ]))),
            JobSetFailureClassification {
                fatal: true,
                side: None,
            }
        );
        assert_eq!(
            classify_jobset_failure(&json!({})),
            JobSetFailureClassification {
                fatal: true,
                side: None,
            }
        );
        // Entries without a name or a failed count read as zero-failure.
        assert_eq!(
            classify_jobset_failure(&status(json!([
                {"name": "controller"},
                {"failed": 5},
            ]))),
            JobSetFailureClassification {
                fatal: true,
                side: None,
            }
        );
    }
}
