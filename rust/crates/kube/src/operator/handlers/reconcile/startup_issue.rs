// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pod startup-blocker extraction and the startup-issue state machine.
//!
//! Ports the pure half of the startup watchdog:
//! `PodStartupIssue` plus its extraction (`_container_startup_issues`,
//! `_pod_scheduling_issue`, `_get_pod_startup_issue`), the durable-state
//! builder `_startup_issue_state`, the message builders, the
//! `_startup_issue_decision` state machine, and `_cached_startup_issue`
//! rehydration. All wall-clock reads are parameters (`now`), so the two
//! thresholds are measured from the durable `firstObservedTime`, never from
//! process time.
//!
//! Python reads Kubernetes objects as either watch dicts or generated
//! models; this port takes only the JSON watch-dict shape
//! (`serde_json::Value`), whose field spellings are camelCase. Where Python's
//! dynamic typing would coerce a non-canonical value (a string
//! `restartCount`, a truthy non-string `message`), the value reads as absent
//! here; those shapes do not occur in kubelet-authored pod status.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::operator::handlers::reconcile::jobset_failure::scheduling_issue_is_structural;
use crate::operator::handlers::reconcile::timestamp;
use aiperf_core::cpython_compat::repr::value_is_truthy;

/// Container `state.waiting.reason` values that mark an image-pull blocker.
pub const IMAGE_PULL_WAITING_REASONS: [&str; 4] = [
    "ErrImageNeverPull",
    "ErrImagePull",
    "ImagePullBackOff",
    "InvalidImageName",
];

/// Waiting reasons that mark a container-configuration blocker.
pub const CONFIG_WAITING_REASONS: [&str; 3] = [
    "CreateContainerConfigError",
    "CreateContainerError",
    "RunContainerError",
];

/// Waiting reasons that mark a crash-loop blocker.
pub const CRASH_LOOP_WAITING_REASONS: [&str; 1] = ["CrashLoopBackOff"];

/// The `status` key carrying the durable startup-issue record.
pub const STARTUP_ISSUE_STATUS_KEY: &str = "startupIssue";

/// `status.startupIssue.category` spellings (the CRD enum).
pub mod categories {
    /// Container configuration is rejected by the kubelet.
    pub const CONTAINER_CONFIG: &str = "ContainerConfig";
    /// The container repeatedly exits after starting.
    pub const CRASH_LOOP: &str = "CrashLoop";
    /// The container image cannot be pulled.
    pub const IMAGE_PULL: &str = "ImagePull";
    /// Scheduling fails for a structural reason (affinity, taints, volumes).
    pub const SCHEDULING_CONSTRAINT: &str = "SchedulingConstraint";
    /// Scheduling is delayed by transient cluster capacity.
    pub const SCHEDULING_DELAY: &str = "SchedulingDelay";
}

/// Every `status.startupIssue.category` value the CRD admits.
///
/// The CRD declares the field as a closed enum, so the apiserver rejects any
/// other value. A record carrying one is not a blocker this operator authored,
/// and re-staging it would make every write of the deadline flow fail schema
/// validation.
const ADMITTED_CATEGORIES: [&str; 5] = [
    categories::CONTAINER_CONFIG,
    categories::CRASH_LOOP,
    categories::IMAGE_PULL,
    categories::SCHEDULING_CONSTRAINT,
    categories::SCHEDULING_DELAY,
];

/// Whether `category` is a value the CRD admits.
fn is_admitted_category(category: &str) -> bool {
    ADMITTED_CATEGORIES.contains(&category)
}

/// `WorkersReady=False` condition reasons and their fixed message.
pub mod condition_reasons {
    /// A terminal-after-threshold blocker is stable.
    pub const POD_STARTUP_BLOCKED: &str = "PodStartupBlocked";
    /// A capacity-only blocker is stable but recoverable.
    pub const SCHEDULING_DELAYED: &str = "SchedulingDelayed";
    /// A previously cached blocker cleared.
    pub const WORKERS_STARTING: &str = "WorkersStarting";
    /// The `WorkersReady=False` message stamped when a blocker clears.
    pub const WORKERS_STARTING_MESSAGE: &str =
        "Startup blocker cleared; waiting for workers to become ready";
    /// A stable terminal blocker failed the job.
    pub const POD_STARTUP_FAILED: &str = "PodStartupFailed";
}

/// The watchdog thresholds the startup-issue state machine measures against.
///
/// Defaults mirror the `AIPERF_K8S_WATCHDOG_*` environment tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartupThresholds {
    /// Seconds a blocker may remain stable before a warning is raised
    /// (`PENDING_THRESHOLD_SECONDS`, default 30).
    pub pending_threshold_seconds: f64,
    /// Seconds a non-recoverable blocker may remain stable before the job is
    /// failed (`PENDING_CRITICAL_THRESHOLD_SECONDS`, default 90).
    pub pending_critical_threshold_seconds: f64,
    /// Restart count at which a stable `CrashLoopBackOff` is terminal
    /// (`CRASHLOOP_RESTART_THRESHOLD`, default 2).
    pub crashloop_restart_threshold: i64,
}

impl Default for StartupThresholds {
    fn default() -> Self {
        Self {
            pending_threshold_seconds: 30.0,
            pending_critical_threshold_seconds: 90.0,
            crashloop_restart_threshold: 2,
        }
    }
}

/// A pod startup blocker observed by the operator.
///
/// Ports `monitor.PodStartupIssue`. `category` stays a plain string (not a
/// closed enum) because [`cached_startup_issue`] rehydrates the record from
/// user-visible CR status, and the Python original accepts any category whose
/// fingerprint round-trips.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PodStartupIssue {
    /// Pod reporting the blocker.
    pub pod_name: String,
    /// Container reporting the blocker, or `pod` for scheduling failures.
    pub container_name: String,
    /// Kubernetes waiting or scheduling reason.
    pub reason: String,
    /// Kubernetes diagnostic message, if present.
    pub message: String,
    /// Stable category used to track the same blocker across reason changes.
    pub category: String,
    /// Whether the operator may fail the job once the blocker is stable.
    pub terminal_after_threshold: bool,
}

impl PodStartupIssue {
    /// The durable identity used by `status.startupIssue`:
    /// `<category>:<podName>:<containerName>`.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        format!(
            "{}:{}:{}",
            self.category, self.pod_name, self.container_name
        )
    }

    /// The deterministic ordering key: terminal-after-threshold blockers
    /// first, then category, pod, and container name, all lexicographic.
    fn sort_key(&self) -> (bool, &str, &str, &str) {
        (
            !self.terminal_after_threshold,
            self.category.as_str(),
            self.pod_name.as_str(),
            self.container_name.as_str(),
        )
    }
}

/// The durable `status.startupIssue` record.
///
/// Serializes with the exact CRD camelCase keys; `firstObservedTime` is the
/// formatted timestamp string the Python operator writes.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StartupIssueState {
    /// The issue's durable identity (`PodStartupIssue::fingerprint`).
    pub fingerprint: String,
    /// Pod reporting the blocker.
    pub pod_name: String,
    /// Container reporting the blocker, or `pod`.
    pub container_name: String,
    /// Kubernetes waiting or scheduling reason.
    pub reason: String,
    /// Kubernetes diagnostic message.
    pub message: String,
    /// Blocker category.
    pub category: String,
    /// Whether a stable blocker may fail the job.
    pub terminal_after_threshold: bool,
    /// When this blocker (by fingerprint) was first observed.
    pub first_observed_time: String,
    /// Whether the stable-blocker warning was already emitted.
    pub warning_emitted: bool,
}

impl StartupIssueState {
    /// The record as the `status.startupIssue` JSON object, with the same
    /// camelCase keys as its `Serialize` impl. Built field by field, so
    /// staging it has no serialization error path.
    #[must_use]
    pub fn to_status_value(&self) -> Value {
        Value::Object(serde_json::Map::from_iter([
            (
                "fingerprint".to_owned(),
                Value::String(self.fingerprint.clone()),
            ),
            ("podName".to_owned(), Value::String(self.pod_name.clone())),
            (
                "containerName".to_owned(),
                Value::String(self.container_name.clone()),
            ),
            ("reason".to_owned(), Value::String(self.reason.clone())),
            ("message".to_owned(), Value::String(self.message.clone())),
            ("category".to_owned(), Value::String(self.category.clone())),
            (
                "terminalAfterThreshold".to_owned(),
                Value::Bool(self.terminal_after_threshold),
            ),
            (
                "firstObservedTime".to_owned(),
                Value::String(self.first_observed_time.clone()),
            ),
            (
                "warningEmitted".to_owned(),
                Value::Bool(self.warning_emitted),
            ),
        ]))
    }
}

/// The status mutation and side effects due for one cached startup issue.
///
/// Ports `monitor._StartupIssueDecision`: the engine lane stages `state`,
/// stamps the `WorkersReady` condition with `condition_message` (reason
/// [`condition_reasons::POD_STARTUP_BLOCKED`] or
/// [`condition_reasons::SCHEDULING_DELAYED`]), emits the warning once when
/// `warning_due`, and fails the job with `error` when `is_critical`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StartupIssueDecision {
    /// The durable state to stage into `status.startupIssue`.
    pub state: StartupIssueState,
    /// The `WorkersReady=False` condition message.
    pub condition_message: String,
    /// Whether the stable-blocker warning is due this tick.
    pub warning_due: bool,
    /// Whether the blocker has been stable past the critical threshold.
    pub is_critical: bool,
    /// The terminal error when `is_critical`.
    pub error: Option<String>,
}

/// A non-empty string member, or `None`; other types read as absent (the
/// Python originals' `... or "unknown"` / `... or ""` chains).
fn member_str(value: Option<&Value>) -> Option<&str> {
    value.and_then(Value::as_str).filter(|s| !s.is_empty())
}

/// Extract actionable waiting states from regular and init containers.
///
/// Mirrors `monitor._container_startup_issues`: init containers are scanned
/// before regular ones, the message falls back to the container image when
/// the kubelet supplied none, and a crash loop only becomes terminal at the
/// restart threshold.
#[must_use]
pub fn container_startup_issues(
    pod: &Value,
    crashloop_restart_threshold: i64,
) -> Vec<PodStartupIssue> {
    let pod_status = pod.get("status").and_then(Value::as_object);
    let pod_name = member_str(
        pod.get("metadata")
            .and_then(Value::as_object)
            .and_then(|m| m.get("name")),
    )
    .unwrap_or("unknown");
    let mut issues = Vec::new();
    let statuses = ["initContainerStatuses", "containerStatuses"]
        .into_iter()
        .filter_map(|key| pod_status.and_then(|s| s.get(key)))
        .filter_map(Value::as_array)
        .flatten();
    for container_status in statuses {
        let waiting = container_status
            .get("state")
            .and_then(|s| s.get("waiting"))
            .and_then(Value::as_object);
        let reason = waiting
            .and_then(|w| w.get("reason"))
            .and_then(Value::as_str);
        let Some(reason) = reason else { continue };
        let (category, terminal) = if IMAGE_PULL_WAITING_REASONS.contains(&reason) {
            (categories::IMAGE_PULL, true)
        } else if CONFIG_WAITING_REASONS.contains(&reason) {
            (categories::CONTAINER_CONFIG, true)
        } else if CRASH_LOOP_WAITING_REASONS.contains(&reason) {
            let restarts = container_status
                .get("restartCount")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            (
                categories::CRASH_LOOP,
                restarts >= crashloop_restart_threshold,
            )
        } else {
            continue;
        };
        let message = member_str(waiting.and_then(|w| w.get("message")))
            .or_else(|| member_str(container_status.get("image")))
            .unwrap_or("");
        issues.push(PodStartupIssue {
            pod_name: pod_name.to_owned(),
            container_name: member_str(container_status.get("name"))
                .unwrap_or("unknown")
                .to_owned(),
            reason: reason.to_owned(),
            message: message.to_owned(),
            category: category.to_owned(),
            terminal_after_threshold: terminal,
        });
    }
    issues
}

/// Extract a `PodScheduled=False`/`Unschedulable` condition, if present.
///
/// Mirrors `monitor._pod_scheduling_issue`: the blocker is terminal exactly
/// when the scheduler message is structural.
#[must_use]
pub fn pod_scheduling_issue(pod: &Value) -> Option<PodStartupIssue> {
    let pod_status = pod.get("status").and_then(Value::as_object);
    let pod_name = member_str(
        pod.get("metadata")
            .and_then(Value::as_object)
            .and_then(|m| m.get("name")),
    )
    .unwrap_or("unknown");
    let conditions = pod_status
        .and_then(|s| s.get("conditions"))
        .and_then(Value::as_array);
    for condition in conditions.into_iter().flatten() {
        if condition.get("type").and_then(Value::as_str) != Some("PodScheduled") {
            continue;
        }
        let status_matches = condition
            .get("status")
            .and_then(Value::as_str)
            .is_some_and(|s| s.to_lowercase() == "false");
        if !status_matches {
            continue;
        }
        if condition.get("reason").and_then(Value::as_str) != Some("Unschedulable") {
            continue;
        }
        let message = member_str(condition.get("message")).unwrap_or("");
        let structural = scheduling_issue_is_structural(message);
        return Some(PodStartupIssue {
            pod_name: pod_name.to_owned(),
            container_name: "pod".to_owned(),
            reason: "Unschedulable".to_owned(),
            message: message.to_owned(),
            category: if structural {
                categories::SCHEDULING_CONSTRAINT
            } else {
                categories::SCHEDULING_DELAY
            }
            .to_owned(),
            terminal_after_threshold: structural,
        });
    }
    None
}

/// Return the highest-priority deterministic startup issue from `pods`.
///
/// Mirrors `monitor._get_pod_startup_issue`: the minimum by
/// (not terminal-after-threshold, category, pod name, container name); ties
/// (identical keys) keep the first observed issue, matching Python's stable
/// `min`.
#[must_use]
pub fn get_pod_startup_issue(
    pods: &[Value],
    crashloop_restart_threshold: i64,
) -> Option<PodStartupIssue> {
    let mut best: Option<PodStartupIssue> = None;
    for pod in pods {
        for issue in container_startup_issues(pod, crashloop_restart_threshold)
            .into_iter()
            .chain(pod_scheduling_issue(pod))
        {
            let replace = match &best {
                None => true,
                Some(current) => issue.sort_key() < current.sort_key(),
            };
            if replace {
                best = Some(issue);
            }
        }
    }
    best
}

/// Format an actionable message for a pod startup blocker.
///
/// Mirrors `monitor._pod_startup_message`.
#[must_use]
pub fn pod_startup_message(name: &str, jobset_name: &str, issue: &PodStartupIssue) -> String {
    let detail = if issue.message.is_empty() {
        String::new()
    } else {
        format!(": {}", issue.message)
    };
    format!(
        "AIPerfJob {name} JobSet {jobset_name} pod {} container {} is blocked by {}{detail}",
        issue.pod_name, issue.container_name, issue.reason
    )
}

/// Describe a startup blocker and its recovery/failure policy.
///
/// Mirrors `monitor._startup_condition_message`: the exact `WorkersReady`
/// condition text, including the `{elapsed:.0f}`/`{critical:.0f}`
/// round-half-to-even rendering Rust's `{:.0}` shares with Python.
#[must_use]
pub fn startup_condition_message(
    name: &str,
    jobset_name: &str,
    issue: &PodStartupIssue,
    elapsed: f64,
    pending_critical_threshold_seconds: f64,
) -> String {
    let base = pod_startup_message(name, jobset_name, issue);
    if issue.terminal_after_threshold {
        return format!(
            "{base}. Observed unchanged for {elapsed:.0}s; the operator fails the job after \
             {pending_critical_threshold_seconds:.0}s. Inspect with `aiperf kube debug \
             --job-id {name}`."
        );
    }
    format!(
        "{base}. Observed for {elapsed:.0}s. This may recover when cluster capacity or \
         dependent resources become available; the operator will not fail the job for this \
         condition alone. Inspect with `aiperf kube debug --job-id {name}`."
    )
}

/// Build durable status for an issue and return its stable duration.
///
/// Mirrors `monitor._startup_issue_state`: the previous record's
/// `firstObservedTime` and `warningEmitted` survive only while the
/// fingerprint is unchanged; an unparsable `firstObservedTime` resets to
/// `now` with zero elapsed; elapsed time never goes negative.
#[must_use]
pub fn startup_issue_state(
    status: &Value,
    issue: &PodStartupIssue,
    now: DateTime<Utc>,
) -> (StartupIssueState, f64) {
    let previous = status
        .get(STARTUP_ISSUE_STATUS_KEY)
        .and_then(Value::as_object);
    let fingerprint = issue.fingerprint();
    let same_issue = previous
        .and_then(|p| p.get("fingerprint"))
        .and_then(Value::as_str)
        == Some(fingerprint.as_str());
    let previous_first_observed = if same_issue {
        previous
            .and_then(|p| p.get("firstObservedTime"))
            .and_then(|v| {
                // Python keeps any truthy value here and resets on parse
                // failure below; only strings can parse, so a truthy non-string
                // takes the same reset path.
                member_str(Some(v))
            })
    } else {
        None
    };
    let (first_observed, elapsed) =
        match previous_first_observed.and_then(timestamp::parse_timestamp) {
            Some(parsed) => (
                previous_first_observed.unwrap_or_default().to_owned(),
                timestamp::elapsed_seconds(now, parsed).max(0.0),
            ),
            None => (timestamp::format_timestamp(now), 0.0),
        };
    let warning_emitted = same_issue
        && previous
            .and_then(|p| p.get("warningEmitted"))
            .is_some_and(value_is_truthy);
    let state = StartupIssueState {
        fingerprint,
        pod_name: issue.pod_name.clone(),
        container_name: issue.container_name.clone(),
        reason: issue.reason.clone(),
        message: issue.message.clone(),
        category: issue.category.clone(),
        terminal_after_threshold: issue.terminal_after_threshold,
        first_observed_time: first_observed,
        warning_emitted,
    };
    (state, elapsed)
}

/// Build the current warning/failure decision for one stable blocker.
///
/// Mirrors `monitor._startup_issue_decision`.
#[must_use]
pub fn startup_issue_decision(
    status: &Value,
    issue: &PodStartupIssue,
    name: &str,
    jobset_name: &str,
    thresholds: &StartupThresholds,
    now: DateTime<Utc>,
) -> StartupIssueDecision {
    let (state, elapsed) = startup_issue_state(status, issue, now);
    let condition_message = startup_condition_message(
        name,
        jobset_name,
        issue,
        elapsed,
        thresholds.pending_critical_threshold_seconds,
    );
    let warning_due = elapsed >= thresholds.pending_threshold_seconds && !state.warning_emitted;
    let is_critical =
        issue.terminal_after_threshold && elapsed >= thresholds.pending_critical_threshold_seconds;
    let error = is_critical.then(|| {
        format!(
            "{}; blocker remained stable for {elapsed:.0}s (critical threshold: {:.0}s)",
            pod_startup_message(name, jobset_name, issue),
            thresholds.pending_critical_threshold_seconds
        )
    });
    StartupIssueDecision {
        state,
        condition_message,
        warning_due,
        is_critical,
        error,
    }
}

/// Rehydrate a validated blocker from durable AIPerfJob status.
///
/// Mirrors `monitor._cached_startup_issue`: every displayed field must be a
/// string, `terminalAfterThreshold` must be a bool, the stored fingerprint must
/// match the recomputed one, and `category` must be one the CRD admits — so a
/// hand-edited `status.startupIssue` can neither steer cleanup at a different
/// pod nor make the operator re-stage a status value its own schema rejects.
#[must_use]
pub fn cached_startup_issue(status: &Value) -> Option<PodStartupIssue> {
    let state = status.get(STARTUP_ISSUE_STATUS_KEY)?.as_object()?;
    let field = |key: &str| state.get(key).and_then(Value::as_str);
    let (Some(pod_name), Some(container_name), Some(reason), Some(message), Some(category)) = (
        field("podName"),
        field("containerName"),
        field("reason"),
        field("message"),
        field("category"),
    ) else {
        return None;
    };
    let terminal_after_threshold = state
        .get("terminalAfterThreshold")
        .and_then(Value::as_bool)?;
    let issue = PodStartupIssue {
        pod_name: pod_name.to_owned(),
        container_name: container_name.to_owned(),
        reason: reason.to_owned(),
        message: message.to_owned(),
        category: category.to_owned(),
        terminal_after_threshold,
    };
    if state.get("fingerprint").and_then(Value::as_str) != Some(issue.fingerprint().as_str()) {
        return None;
    }
    // The CRD declares `category` as a closed enum, so a record carrying any
    // other value cannot be written back: staging it makes every deadline
    // status write fail schema validation and retry forever, and the blocker
    // can never be aged or terminalized. The fingerprint check above cannot
    // catch this — the fingerprint embeds the category, so a forged record is
    // internally consistent. Refuse the record instead of re-staging it.
    if !is_admitted_category(&issue.category) {
        return None;
    }
    Some(issue)
}

/// The `WorkersReady=False` reason for an active blocker.
///
/// Mirrors the reason selection in `monitor._apply_startup_issue_decision`.
#[must_use]
pub fn blocked_condition_reason(issue: &PodStartupIssue) -> &'static str {
    if issue.terminal_after_threshold {
        condition_reasons::POD_STARTUP_BLOCKED
    } else {
        condition_reasons::SCHEDULING_DELAYED
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const THRESHOLDS: StartupThresholds = StartupThresholds {
        pending_threshold_seconds: 30.0,
        pending_critical_threshold_seconds: 90.0,
        crashloop_restart_threshold: 2,
    };

    fn at(secs: i64) -> DateTime<Utc> {
        DateTime::from_timestamp(secs, 0).expect("in range")
    }

    #[test]
    fn to_status_value_matches_the_serde_shape() {
        let state = StartupIssueState {
            fingerprint: "fp".to_owned(),
            pod_name: "pod-0".to_owned(),
            container_name: "worker".to_owned(),
            reason: "ImagePullBackOff".to_owned(),
            message: "pull \"x\" failed".to_owned(),
            category: "image".to_owned(),
            terminal_after_threshold: true,
            first_observed_time: "2026-01-01T00:00:00Z".to_owned(),
            warning_emitted: false,
        };
        assert_eq!(
            state.to_status_value(),
            serde_json::to_value(&state).unwrap()
        );
    }

    fn pod_with_waiting(name: &str, reason: &str, message: &str, restart_count: i64) -> Value {
        json!({
            "metadata": {"name": name},
            "status": {
                "containerStatuses": [{
                    "name": "worker",
                    "image": "img:1",
                    "restartCount": restart_count,
                    "state": {"waiting": {"reason": reason, "message": message}},
                }],
            },
        })
    }

    #[test]
    fn container_issues_classify_the_waiting_reason_sets() {
        for reason in IMAGE_PULL_WAITING_REASONS {
            let issues = container_startup_issues(&pod_with_waiting("p", reason, "m", 0), 2);
            assert_eq!(issues.len(), 1);
            assert_eq!(issues[0].category, categories::IMAGE_PULL);
            assert!(issues[0].terminal_after_threshold);
        }
        for reason in CONFIG_WAITING_REASONS {
            let issues = container_startup_issues(&pod_with_waiting("p", reason, "", 0), 2);
            assert_eq!(issues[0].category, categories::CONTAINER_CONFIG);
            assert!(issues[0].terminal_after_threshold);
            // Empty kubelet message falls back to the image reference.
            assert_eq!(issues[0].message, "img:1");
        }
        // CrashLoopBackOff is terminal only at the restart threshold.
        let below = container_startup_issues(&pod_with_waiting("p", "CrashLoopBackOff", "m", 1), 2);
        assert_eq!(below[0].category, categories::CRASH_LOOP);
        assert!(!below[0].terminal_after_threshold);
        let at_limit =
            container_startup_issues(&pod_with_waiting("p", "CrashLoopBackOff", "m", 2), 2);
        assert!(at_limit[0].terminal_after_threshold);
        // Unknown waiting reasons are skipped, as are running containers.
        assert!(
            container_startup_issues(&pod_with_waiting("p", "ContainerCreating", "", 0), 2)
                .is_empty()
        );
    }

    #[test]
    fn container_issues_scan_init_containers_first_and_fill_names() {
        let pod = json!({
            "metadata": {},
            "status": {
                "initContainerStatuses": [{
                    "name": "init",
                    "state": {"waiting": {"reason": "ErrImagePull"}},
                }],
                "containerStatuses": [{
                    "name": "main",
                    "state": {"waiting": {"reason": "CrashLoopBackOff", "message": "x"}},
                    "restartCount": 9,
                }],
            },
        });
        let issues = container_startup_issues(&pod, 2);
        assert_eq!(issues.len(), 2);
        assert_eq!(issues[0].container_name, "init");
        assert_eq!(issues[1].container_name, "main");
        // Missing pod name and message read as the documented fallbacks.
        assert_eq!(issues[0].pod_name, "unknown");
        assert_eq!(issues[0].message, "");
    }

    #[test]
    fn scheduling_issue_splits_structural_from_transient() {
        let pod = |message: &str| {
            json!({
                "metadata": {"name": "p"},
                "status": {
                    "conditions": [{
                        "type": "PodScheduled",
                        "status": "False",
                        "reason": "Unschedulable",
                        "message": message,
                    }],
                },
            })
        };
        let structural = pod_scheduling_issue(&pod("0/3 nodes had untolerated taint {gpu: true}."))
            .expect("issue");
        assert_eq!(structural.category, categories::SCHEDULING_CONSTRAINT);
        assert!(structural.terminal_after_threshold);
        assert_eq!(structural.container_name, "pod");
        let transient = pod_scheduling_issue(&pod("0/3 nodes: Insufficient cpu.")).expect("issue");
        assert_eq!(transient.category, categories::SCHEDULING_DELAY);
        assert!(!transient.terminal_after_threshold);
        // Non-matching conditions are ignored.
        assert!(
            pod_scheduling_issue(&json!({
                "metadata": {"name": "p"},
                "status": {"conditions": [{"type": "PodScheduled", "status": "True"}]},
            }))
            .is_none()
        );
        assert!(
            pod_scheduling_issue(&json!({
                "metadata": {"name": "p"},
                "status": {"conditions": [{
                    "type": "PodScheduled", "status": "False", "reason": "PodCompleted",
                }]},
            }))
            .is_none()
        );
    }

    #[test]
    fn get_pod_startup_issue_orders_terminal_first_then_lexicographic() {
        let pods = vec![
            pod_with_waiting("z-pod", "CrashLoopBackOff", "m", 0), // non-terminal
            pod_with_waiting("a-pod", "ErrImagePull", "m", 0),     // terminal
        ];
        let issue = get_pod_startup_issue(&pods, 2).expect("an issue");
        assert_eq!(issue.pod_name, "a-pod");
        // Two terminal issues: category order decides (ContainerConfig < ImagePull).
        let pods = vec![
            pod_with_waiting("a-pod", "ImagePullBackOff", "m", 0),
            pod_with_waiting("b-pod", "CreateContainerConfigError", "m", 0),
        ];
        let issue = get_pod_startup_issue(&pods, 2).expect("an issue");
        assert_eq!(issue.category, categories::CONTAINER_CONFIG);
        assert!(get_pod_startup_issue(&[], 2).is_none());
        assert!(get_pod_startup_issue(&[json!({"metadata": {}})], 2).is_none());
    }

    #[test]
    fn fingerprint_is_category_pod_container() {
        let issue = PodStartupIssue {
            pod_name: "p".to_owned(),
            container_name: "c".to_owned(),
            reason: "ErrImagePull".to_owned(),
            message: String::new(),
            category: categories::IMAGE_PULL.to_owned(),
            terminal_after_threshold: true,
        };
        assert_eq!(issue.fingerprint(), "ImagePull:p:c");
    }

    #[test]
    fn pod_startup_message_matches_the_python_spelling() {
        let mut issue = get_pod_startup_issue(&[pod_with_waiting("p", "ErrImagePull", "", 0)], 2)
            .expect("an issue");
        assert_eq!(
            pod_startup_message("job", "aiperf-job", &issue),
            "AIPerfJob job JobSet aiperf-job pod p container worker is blocked by ErrImagePull: img:1"
        );
        issue.message = "back-off pulling image".to_owned();
        assert_eq!(
            pod_startup_message("job", "aiperf-job", &issue),
            "AIPerfJob job JobSet aiperf-job pod p container worker is blocked by ErrImagePull: back-off pulling image"
        );
    }

    #[test]
    fn startup_issue_state_preserves_first_observed_while_fingerprint_is_stable() {
        let issue = get_pod_startup_issue(&[pod_with_waiting("p", "ErrImagePull", "m", 0)], 2)
            .expect("an issue");
        let started = at(1_000);
        let (state, elapsed) = startup_issue_state(&json!({}), &issue, started);
        assert_eq!(elapsed, 0.0);
        assert_eq!(state.first_observed_time, "1970-01-01T00:16:40Z");
        assert!(!state.warning_emitted);

        let status = json!({"startupIssue": serde_json::to_value(&state).expect("serialize")});
        let (aged, elapsed) = startup_issue_state(&status, &issue, at(1_045));
        assert_eq!(elapsed, 45.0);
        assert_eq!(aged.first_observed_time, "1970-01-01T00:16:40Z");

        // A different fingerprint starts a fresh observation window.
        let other = PodStartupIssue {
            category: categories::CRASH_LOOP.to_owned(),
            ..issue.clone()
        };
        let (fresh, elapsed) = startup_issue_state(&status, &other, at(1_045));
        assert_eq!(elapsed, 0.0);
        assert_eq!(fresh.first_observed_time, "1970-01-01T00:17:25Z");
    }

    #[test]
    fn startup_issue_state_resets_an_unparsable_first_observed_time() {
        let issue = get_pod_startup_issue(&[pod_with_waiting("p", "ErrImagePull", "m", 0)], 2)
            .expect("an issue");
        let status = json!({
            "startupIssue": {
                "fingerprint": issue.fingerprint(),
                "firstObservedTime": "not-a-timestamp",
                "warningEmitted": true,
            },
        });
        let (state, elapsed) = startup_issue_state(&status, &issue, at(2_000));
        assert_eq!(elapsed, 0.0);
        assert_eq!(state.first_observed_time, "1970-01-01T00:33:20Z");
        // warningEmitted survives the reset: the fingerprint still matches.
        assert!(state.warning_emitted);
    }

    #[test]
    fn startup_issue_decision_gates_warning_and_critical() {
        let issue = get_pod_startup_issue(&[pod_with_waiting("p", "ErrImagePull", "m", 0)], 2)
            .expect("an issue");
        let first_observed = timestamp::format_timestamp(at(10_000));
        let status = |warning_emitted: bool| {
            json!({
                "startupIssue": {
                    "fingerprint": issue.fingerprint(),
                    "firstObservedTime": first_observed,
                    "warningEmitted": warning_emitted,
                },
            })
        };

        // Below the warning threshold: nothing due.
        let decision = startup_issue_decision(
            &status(false),
            &issue,
            "job",
            "aiperf-job",
            &THRESHOLDS,
            at(10_029),
        );
        assert!(!decision.warning_due);
        assert!(!decision.is_critical);
        assert_eq!(decision.error, None);

        // At the warning threshold: warning due once, exact terminal message.
        let decision = startup_issue_decision(
            &status(false),
            &issue,
            "job",
            "aiperf-job",
            &THRESHOLDS,
            at(10_030),
        );
        assert!(decision.warning_due);
        assert!(!decision.is_critical);
        assert_eq!(
            decision.condition_message,
            "AIPerfJob job JobSet aiperf-job pod p container worker is blocked by ErrImagePull: m. \
             Observed unchanged for 30s; the operator fails the job after 90s. \
             Inspect with `aiperf kube debug --job-id job`."
        );
        let decision = startup_issue_decision(
            &status(true),
            &issue,
            "job",
            "aiperf-job",
            &THRESHOLDS,
            at(10_030),
        );
        assert!(!decision.warning_due);

        // At the critical threshold: terminal error with the exact spelling.
        let decision = startup_issue_decision(
            &status(true),
            &issue,
            "job",
            "aiperf-job",
            &THRESHOLDS,
            at(10_090),
        );
        assert!(decision.is_critical);
        assert_eq!(
            decision.error.as_deref(),
            Some(
                "AIPerfJob job JobSet aiperf-job pod p container worker is blocked by ErrImagePull: m; \
                 blocker remained stable for 90s (critical threshold: 90s)"
            )
        );
    }

    #[test]
    fn startup_issue_decision_never_terminalizes_a_transient_delay() {
        let pod = json!({
            "metadata": {"name": "p"},
            "status": {
                "conditions": [{
                    "type": "PodScheduled",
                    "status": "False",
                    "reason": "Unschedulable",
                    "message": "0/3 nodes: Insufficient cpu.",
                }],
            },
        });
        let issue = pod_scheduling_issue(&pod).expect("an issue");
        let status = json!({
            "startupIssue": {
                "fingerprint": issue.fingerprint(),
                "firstObservedTime": timestamp::format_timestamp(at(0)),
            },
        });
        let decision = startup_issue_decision(
            &status,
            &issue,
            "job",
            "aiperf-job",
            &THRESHOLDS,
            at(100_000),
        );
        assert!(decision.warning_due);
        assert!(!decision.is_critical);
        assert_eq!(decision.error, None);
        assert_eq!(
            decision.condition_message,
            "AIPerfJob job JobSet aiperf-job pod p container pod is blocked by Unschedulable: \
             0/3 nodes: Insufficient cpu.. Observed for 100000s. This may recover when cluster \
             capacity or dependent resources become available; the operator will not fail the \
             job for this condition alone. Inspect with `aiperf kube debug --job-id job`."
        );
        assert_eq!(
            blocked_condition_reason(&issue),
            condition_reasons::SCHEDULING_DELAYED
        );
    }

    #[test]
    fn cached_startup_issue_validates_the_fingerprint_round_trip() {
        let issue = get_pod_startup_issue(&[pod_with_waiting("p", "ErrImagePull", "m", 0)], 2)
            .expect("an issue");
        let (state, _) = startup_issue_state(&json!({}), &issue, at(5));
        let status = json!({"startupIssue": serde_json::to_value(&state).expect("serialize")});
        assert_eq!(cached_startup_issue(&status), Some(issue));

        // A fingerprint that does not match the displayed fields is refused.
        let mut forged = serde_json::to_value(&state).expect("serialize");
        forged["fingerprint"] = json!("ImagePull:other-pod:worker");
        assert_eq!(cached_startup_issue(&json!({"startupIssue": forged})), None);

        // Missing or mistyped fields are refused.
        assert_eq!(cached_startup_issue(&json!({})), None);
        assert_eq!(cached_startup_issue(&json!({"startupIssue": null})), None);
        let mut mistyped = serde_json::to_value(&state).expect("serialize");
        mistyped["terminalAfterThreshold"] = json!("true");
        assert_eq!(
            cached_startup_issue(&json!({"startupIssue": mistyped})),
            None
        );
    }

    #[test]
    fn cached_startup_issue_refuses_a_category_outside_the_crd_enum() {
        // `status.startupIssue.category` is a closed enum in both the shipped
        // and the oracle CRD. A status written by an out-of-band writer (or by
        // an operator build whose enum was wider) can carry a value the
        // apiserver would now reject; rehydrating it and staging it back makes
        // every deadline write fail schema validation, so the blocker can never
        // be aged or terminalized. The record is not one this operator
        // authored, so it is refused like a mismatched fingerprint.
        let issue = get_pod_startup_issue(&[pod_with_waiting("p", "ErrImagePull", "m", 0)], 2)
            .expect("an issue");
        let (state, _) = startup_issue_state(&json!({}), &issue, at(5));
        let mut forged = serde_json::to_value(&state).expect("serialize");
        forged["category"] = json!("Bogus");
        // Keep the fingerprint internally consistent so only the enum check can
        // refuse it.
        forged["fingerprint"] = json!("Bogus:p:worker");
        assert_eq!(
            cached_startup_issue(&json!({"startupIssue": forged})),
            None,
            "a category outside the CRD enum must not be rehydrated"
        );

        // Every category the CRD admits still round-trips.
        for category in [
            categories::CONTAINER_CONFIG,
            categories::CRASH_LOOP,
            categories::IMAGE_PULL,
            categories::SCHEDULING_CONSTRAINT,
            categories::SCHEDULING_DELAY,
        ] {
            let mut admitted = serde_json::to_value(&state).expect("serialize");
            admitted["category"] = json!(category);
            admitted["fingerprint"] = json!(format!("{category}:p:worker"));
            assert!(
                cached_startup_issue(&json!({"startupIssue": admitted})).is_some(),
                "{category} is a CRD-admitted category"
            );
        }
    }

    #[test]
    fn startup_issue_state_serializes_with_the_crd_keys() {
        let issue = get_pod_startup_issue(&[pod_with_waiting("p", "ErrImagePull", "m", 0)], 2)
            .expect("an issue");
        let (state, _) = startup_issue_state(&json!({}), &issue, at(0));
        assert_eq!(
            serde_json::to_value(&state).expect("serialize"),
            json!({
                "fingerprint": "ImagePull:p:worker",
                "podName": "p",
                "containerName": "worker",
                "reason": "ErrImagePull",
                "message": "m",
                "category": "ImagePull",
                "terminalAfterThreshold": true,
                "firstObservedTime": "1970-01-01T00:00:00Z",
                "warningEmitted": false,
            })
        );
    }
}
