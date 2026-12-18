// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerfJob lifecycle phase and condition vocabulary.
//!
//! Both layers need these: the operator stamps them onto CR status, and the
//! native `aiperf kube` client reads them back to render phase columns, gate
//! `kubectl wait --for=condition=Complete`, and diagnose stuck jobs. Keeping
//! the vocabulary here is what lets a reader depend on it without pulling in
//! the operator's reconcile machinery.

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// AIPerfJob lifecycle phase.
///
/// The wire spelling is the variant name, matching the CRD's `phase` enum.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
pub enum Phase {
    /// Resources created, waiting for pods to start.
    Pending,
    /// JobSet suspended by Kueue, waiting for quota admission.
    Queued,
    /// Pods starting, services initializing.
    Initializing,
    /// Job actively executing.
    Running,
    /// Job finished successfully.
    Completed,
    /// Job failed due to an error.
    Failed,
    /// Job was cancelled by the user.
    Cancelled,
}

impl Phase {
    /// The exact `status.phase` spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "Pending",
            Self::Queued => "Queued",
            Self::Initializing => "Initializing",
            Self::Running => "Running",
            Self::Completed => "Completed",
            Self::Failed => "Failed",
            Self::Cancelled => "Cancelled",
        }
    }

    /// Whether the job has reached a final lifecycle phase.
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }

    /// Coerce a raw `status.phase` string into a phase.
    ///
    /// Match is case-insensitive, mirroring the Python `CaseInsensitiveStrEnum`.
    /// An unrecognized value falls back to [`Phase::Pending`] so a phase string
    /// written by a newer operator cannot crash an older reconcile tick.
    #[must_use]
    pub fn from_status_str(value: &str) -> Self {
        match value.to_ascii_lowercase().as_str() {
            "queued" => Self::Queued,
            "initializing" => Self::Initializing,
            "running" => Self::Running,
            "completed" => Self::Completed,
            "failed" => Self::Failed,
            "cancelled" => Self::Cancelled,
            _ => Self::Pending,
        }
    }
}

/// Condition types tracked on AIPerfJob status.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
pub enum ConditionType {
    /// The submitted spec passed validation.
    ConfigValid,
    /// The benchmark endpoint answered a reachability probe.
    EndpointReachable,
    /// The preflight check set passed.
    PreflightPassed,
    /// The JobSet and its supporting objects were created.
    ResourcesCreated,
    /// Every expected worker group reported ready.
    WorkersReady,
    /// Shutdown delivery is not proof that worker processes have exited.
    /// Unknown means exit has not been confirmed, including after delivery.
    WorkersStopped,
    /// The benchmark is actively executing.
    BenchmarkRunning,
    /// Dataset availability for the run.
    ///
    /// Set to `False` with reason `DatasetUnavailable` when native workload
    /// dataset preparation fails before or during worker startup.
    DatasetReady,
    /// Results are present on the operator's storage.
    ResultsAvailable,
    /// The runs index write succeeded.
    ///
    /// Set to `False` when the index write fails; results remain on disk.
    IndexUpdated,
    /// Preflight succeeded but at least one check produced a warning.
    ///
    /// Observable through `kubectl get aiperfjob -o jsonpath`, so admins can
    /// alert on degraded-but-passing cluster conditions without scraping
    /// events.
    PreflightHasWarnings,
    /// The job finished successfully and results are available.
    ///
    /// Mirrors the `batchv1.Job` `Complete` condition so
    /// `kubectl wait --for=condition=Complete aiperfjob/<name>` works
    /// identically to a Job. Mutually exclusive with [`ConditionType::Failed`].
    Complete,
    /// The job terminated unexpectedly.
    ///
    /// Mirrors the `batchv1.Job` `Failed` condition and is mutually exclusive
    /// with [`ConditionType::Complete`]. A user-cancelled job sets neither:
    /// `phase=Cancelled` with no terminal condition is the cancel signal,
    /// matching `batchv1.Job`, which does not treat cancellation as a failure.
    Failed,
}

impl ConditionType {
    /// The exact `status.conditions[].type` spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ConfigValid => "ConfigValid",
            Self::EndpointReachable => "EndpointReachable",
            Self::PreflightPassed => "PreflightPassed",
            Self::ResourcesCreated => "ResourcesCreated",
            Self::WorkersReady => "WorkersReady",
            Self::WorkersStopped => "WorkersStopped",
            Self::BenchmarkRunning => "BenchmarkRunning",
            Self::DatasetReady => "DatasetReady",
            Self::ResultsAvailable => "ResultsAvailable",
            Self::IndexUpdated => "IndexUpdated",
            Self::PreflightHasWarnings => "PreflightHasWarnings",
            Self::Complete => "Complete",
            Self::Failed => "Failed",
        }
    }

    /// Parse a `status.conditions[].type` value.
    ///
    /// Matches case-insensitively, like Python's `CaseInsensitiveStrEnum`.
    /// Returns `None` for a type this build does not know; raw status merges
    /// preserve those foreign types outside the typed manager.
    /// Named `parse` rather than `from_str` because it yields an `Option`
    /// rather than a `Result`, and shadowing the `FromStr` trait method would
    /// make the failure mode easy to miss at a call site.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "configvalid" => Some(Self::ConfigValid),
            "endpointreachable" => Some(Self::EndpointReachable),
            "preflightpassed" => Some(Self::PreflightPassed),
            "resourcescreated" => Some(Self::ResourcesCreated),
            "workersready" => Some(Self::WorkersReady),
            "workersstopped" => Some(Self::WorkersStopped),
            "benchmarkrunning" => Some(Self::BenchmarkRunning),
            "datasetready" => Some(Self::DatasetReady),
            "resultsavailable" => Some(Self::ResultsAvailable),
            "indexupdated" => Some(Self::IndexUpdated),
            "preflighthaswarnings" => Some(Self::PreflightHasWarnings),
            "complete" => Some(Self::Complete),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// The `status` field of one condition.
///
/// Stored as the string `"True"`/`"False"` to match the kubectl-visible
/// serialized form. `Unknown` is what an externally authored condition with no
/// status normalizes to, so a later reconcile cannot trip over it.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub enum ConditionStatus {
    /// The condition holds.
    True,
    /// The condition does not hold.
    False,
    /// The condition's state is not known.
    ///
    /// The default, so a condition authored outside this operator that omits
    /// `status` decodes instead of failing the whole status read.
    #[default]
    Unknown,
}

impl ConditionStatus {
    /// The exact serialized spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::True => "True",
            Self::False => "False",
            Self::Unknown => "Unknown",
        }
    }
}

/// One entry of `status.conditions`.
///
/// `reason` and `message` are optional because a condition authored outside
/// this operator may omit them, and the Python manager stores such a condition
/// as-is rather than filling the gap. Re-serializing an absent field as absent
/// is what keeps a foreign condition byte-stable across a reconcile.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Condition {
    /// The aspect of resource state this entry tracks.
    #[serde(rename = "type")]
    pub condition_type: String,
    /// Whether the condition holds; absent decodes to [`ConditionStatus::Unknown`].
    #[serde(default)]
    pub status: ConditionStatus,
    /// Short CamelCase reason for the current state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Human-readable detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// When the condition's `status` last changed.
    ///
    /// Optional because the CRD does not require it: an externally authored
    /// condition may omit it, and the Python manager stores such a condition
    /// as-is. Keeping an absent value absent is what makes re-serialization
    /// byte-stable for a condition this operator did not write.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_transition_time: Option<String>,
    /// Unrecognized properties retained from externally authored conditions.
    ///
    /// Reads and staged merges preserve these verbatim; explicitly setting a
    /// condition replaces its whole entry, matching Python's raw-dict manager.
    #[serde(flatten)]
    pub extra_fields: Map<String, Value>,
}

/// Ordered condition state for one resource.
///
/// Order is first-insertion order, which is observable in the serialized
/// `status.conditions` list: updating an existing condition keeps its position
/// and only appends a condition that was not present before.
///
/// `lastTransitionTime` is preserved across calls where the condition's
/// `status` does not change, and updated only on an actual transition. This
/// matches upstream Kubernetes condition semantics.
#[derive(Debug, Default)]
pub struct ConditionManager {
    conditions: IndexMap<ConditionType, Condition>,
    dirty: bool,
}

impl ConditionManager {
    /// Create an empty manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuild a manager from an existing `status.conditions` list.
    ///
    /// Entries whose `type` this build does not recognize are skipped.
    /// An entry with no `status` normalizes to [`ConditionStatus::Unknown`]
    /// rather than being dropped: externally authored conditions (GitOps tools,
    /// `kubectl` edits, third-party controllers) may carry a valid type and
    /// omit status, and a later reconcile must not trip over that.
    #[must_use]
    pub fn from_conditions(conditions: &[Condition]) -> Self {
        let mut manager = Self::new();
        for condition in conditions {
            let Some(condition_type) = ConditionType::parse(&condition.condition_type) else {
                continue;
            };
            manager.conditions.insert(condition_type, condition.clone());
        }
        manager
    }

    /// Rebuild a manager from a raw `status` object.
    ///
    /// The faithful port of the Python `ConditionManager.from_status`: it reads
    /// `status.conditions`, skips any entry that is not an object, is missing
    /// `type`, or names a type this build does not recognize, and normalizes a
    /// missing `status` to [`ConditionStatus::Unknown`].
    ///
    /// **This manager is lossy by design.** A skipped entry — most importantly a
    /// foreign condition type such as a controller's `ControllerObserved` — is
    /// absent from [`Self::to_list`], so a status patch built from this manager
    /// alone would drop it. Every writer that patches `status.conditions` must
    /// therefore merge the built list back over the live list by condition
    /// `type` (see `aiperf_kube::operator::handlers::reconcile::status_merge`) rather than replacing it.
    #[must_use]
    pub fn from_status(status: Option<&Value>) -> Self {
        let Some(entries) = status
            .and_then(|status| status.get("conditions"))
            .and_then(Value::as_array)
        else {
            return Self::new();
        };
        let parsed: Vec<Condition> = entries
            .iter()
            .filter_map(|entry| serde_json::from_value(entry.clone()).ok())
            .collect();
        Self::from_conditions(&parsed)
    }

    /// Fold a raw conditions list into the manager, per condition `type`.
    ///
    /// Ports the condition half of `completion._merge_staged_status`: a staged
    /// (terminal) entry replaces an existing entry of the same type wholesale
    /// — including its `lastTransitionTime` — and appends otherwise. Entries
    /// that are not objects or whose `type` this build does not recognize are
    /// skipped: the manager is lossy by design (see [`Self::from_status`]),
    /// and the overlay-level merge is what carries foreign types through.
    pub fn merge_from_list(&mut self, conditions: &[Value]) {
        for entry in conditions {
            let Ok(condition) = serde_json::from_value::<Condition>(entry.clone()) else {
                continue;
            };
            let Some(condition_type) = ConditionType::parse(&condition.condition_type) else {
                continue;
            };
            self.conditions.insert(condition_type, condition);
            self.dirty = true;
        }
    }

    /// Set or update a condition, stamping `now` when the status changes.
    ///
    /// `now` is supplied by the caller rather than read from the wall clock so
    /// this crate stays clock-free and the operator can route timing through
    /// its injected clock.
    pub fn set_condition(
        &mut self,
        condition_type: ConditionType,
        status: ConditionStatus,
        reason: &str,
        message: &str,
        now: &str,
    ) {
        let last_transition_time = match self.conditions.get(&condition_type) {
            Some(existing) if existing.status == status => existing.last_transition_time.clone(),
            _ => Some(now.to_owned()),
        };
        self.conditions.insert(
            condition_type,
            Condition {
                condition_type: condition_type.as_str().to_owned(),
                status,
                reason: Some(reason.to_owned()),
                message: Some(message.to_owned()),
                last_transition_time,
                extra_fields: Map::new(),
            },
        );
        self.dirty = true;
    }

    /// Set a condition to `True`.
    pub fn set_true(
        &mut self,
        condition_type: ConditionType,
        reason: &str,
        message: &str,
        now: &str,
    ) {
        self.set_condition(condition_type, ConditionStatus::True, reason, message, now);
    }

    /// Set a condition to `False`.
    pub fn set_false(
        &mut self,
        condition_type: ConditionType,
        reason: &str,
        message: &str,
        now: &str,
    ) {
        self.set_condition(condition_type, ConditionStatus::False, reason, message, now);
    }

    /// Whether the condition is present and `True`.
    #[must_use]
    pub fn is_true(&self, condition_type: ConditionType) -> bool {
        self.conditions
            .get(&condition_type)
            .is_some_and(|condition| condition.status == ConditionStatus::True)
    }

    /// Read one condition's current state.
    ///
    /// Ports `ConditionManager.get_condition`: handlers consult the manager
    /// (not the status snapshot) so a condition updated earlier in the same
    /// reconcile cycle is read with its new value.
    #[must_use]
    pub fn get(&self, condition_type: ConditionType) -> Option<&Condition> {
        self.conditions.get(&condition_type)
    }

    /// Whether any condition changed since construction.
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// The conditions in insertion order, ready to serialize into status.
    #[must_use]
    pub fn to_list(&self) -> Vec<Condition> {
        self.conditions.values().cloned().collect()
    }

    /// Whether the manager holds no conditions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }
}

/// Internal-to-CRD key aliases for `status.workers`.
///
/// The controller reports snake_case keys; the CR exposes camelCase ones.
/// Both spellings are accepted on input so a snapshot from either writer
/// normalizes to the CR-facing keys.
pub const WORKER_AGGREGATE_STATUS_KEY_ALIASES: [(&str, &str); 6] = [
    ("routerConnected", "router_connected"),
    ("readyRecordProcessors", "ready_record_processors"),
    ("declaredRecordProcessors", "declared_record_processors"),
    ("readyPods", "ready_pods"),
    ("totalPods", "total_pods"),
    ("degradedPods", "degraded_pods"),
];

/// Normalize one `status.workers` key to its CR-facing camelCase spelling.
///
/// An unrecognized key is returned unchanged, so a newer controller field is
/// carried through rather than silently dropped.
#[must_use]
pub fn worker_aggregate_crd_key(key: &str) -> &str {
    for (crd_key, internal_key) in WORKER_AGGREGATE_STATUS_KEY_ALIASES {
        if key == crd_key || key == internal_key {
            return crd_key;
        }
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0: &str = "2026-10-26T03:00:00.000000Z";
    const T1: &str = "2026-10-26T03:05:00.000000Z";

    #[test]
    fn phase_spellings_and_terminality() {
        assert_eq!(Phase::Pending.as_str(), "Pending");
        assert_eq!(Phase::Queued.as_str(), "Queued");
        assert_eq!(Phase::Initializing.as_str(), "Initializing");
        assert_eq!(Phase::Running.as_str(), "Running");
        assert_eq!(Phase::Completed.as_str(), "Completed");
        assert_eq!(Phase::Failed.as_str(), "Failed");
        assert_eq!(Phase::Cancelled.as_str(), "Cancelled");

        assert!(Phase::Completed.is_terminal());
        assert!(Phase::Failed.is_terminal());
        assert!(Phase::Cancelled.is_terminal());
        assert!(!Phase::Running.is_terminal());
        assert!(!Phase::Pending.is_terminal());
    }

    #[test]
    fn unknown_phase_falls_back_to_pending() {
        assert_eq!(Phase::from_status_str("Running"), Phase::Running);
        assert_eq!(Phase::from_status_str("running"), Phase::Running);
        assert_eq!(Phase::from_status_str("SomeFuturePhase"), Phase::Pending);
        assert_eq!(Phase::from_status_str(""), Phase::Pending);
    }

    #[test]
    fn condition_type_round_trips_and_rejects_unknown() {
        for condition_type in [
            ConditionType::ConfigValid,
            ConditionType::EndpointReachable,
            ConditionType::PreflightPassed,
            ConditionType::ResourcesCreated,
            ConditionType::WorkersReady,
            ConditionType::BenchmarkRunning,
            ConditionType::DatasetReady,
            ConditionType::ResultsAvailable,
            ConditionType::IndexUpdated,
            ConditionType::PreflightHasWarnings,
            ConditionType::Complete,
            ConditionType::Failed,
        ] {
            for spelling in [
                condition_type.as_str().to_owned(),
                condition_type.as_str().to_ascii_lowercase(),
                condition_type.as_str().to_ascii_uppercase(),
            ] {
                assert_eq!(ConditionType::parse(&spelling), Some(condition_type));
            }
        }
        assert_eq!(ConditionType::parse("SomethingElse"), None);
    }

    #[test]
    fn parity_lowercase_condition_types_are_read_and_merged() {
        let raw = serde_json::json!([{
            "type": "workersready", "status": "True", "reason": "AllUp",
        }]);
        let conditions: Vec<Condition> = serde_json::from_value(raw.clone()).expect("decode");
        let mut manager = ConditionManager::from_conditions(&conditions);
        assert!(manager.is_true(ConditionType::WorkersReady));
        assert_eq!(
            serde_json::to_value(manager.to_list()).expect("serialize"),
            raw
        );

        manager.merge_from_list(&[serde_json::json!({
            "type": "WORKERSREADY", "status": "False", "reason": "Starting",
        })]);
        assert!(!manager.is_true(ConditionType::WorkersReady));
        assert_eq!(manager.to_list().len(), 1);
        assert_eq!(
            manager
                .get(ConditionType::WorkersReady)
                .expect("condition")
                .reason
                .as_deref(),
            Some("Starting")
        );
    }

    #[test]
    fn parity_unknown_condition_fields_survive_manager_round_trip() {
        let raw = serde_json::json!([{
            "type": "WorkersReady", "status": "True", "reason": "AllUp",
            "observedGeneration": 17,
            "gitops.example.com/details": {"source": "external", "checks": [1, null, true]},
        }]);
        let conditions: Vec<Condition> = serde_json::from_value(raw.clone()).expect("decode");
        let manager = ConditionManager::from_conditions(&conditions);
        assert_eq!(
            serde_json::to_value(manager.to_list()).expect("serialize"),
            raw
        );

        let mut merged = ConditionManager::new();
        merged.merge_from_list(raw.as_array().expect("array"));
        assert_eq!(
            serde_json::to_value(merged.to_list()).expect("serialize"),
            raw
        );
    }

    #[test]
    fn transition_time_is_preserved_when_status_is_unchanged() {
        let mut manager = ConditionManager::new();
        manager.set_true(ConditionType::ConfigValid, "Valid", "", T0);
        assert_eq!(
            manager.to_list()[0].last_transition_time.as_deref(),
            Some(T0)
        );

        // Same status: the transition time must not move.
        manager.set_true(ConditionType::ConfigValid, "StillValid", "", T1);
        assert_eq!(
            manager.to_list()[0].last_transition_time.as_deref(),
            Some(T0)
        );
        assert_eq!(manager.to_list()[0].reason.as_deref(), Some("StillValid"));

        // Status change: the transition time moves.
        manager.set_false(ConditionType::ConfigValid, "Invalid", "", T1);
        assert_eq!(
            manager.to_list()[0].last_transition_time.as_deref(),
            Some(T1)
        );
    }

    #[test]
    fn insertion_order_is_preserved_across_updates() {
        let mut manager = ConditionManager::new();
        manager.set_true(ConditionType::ConfigValid, "a", "", T0);
        manager.set_true(ConditionType::ResourcesCreated, "b", "", T0);
        manager.set_true(ConditionType::WorkersReady, "c", "", T0);

        // Update the first condition; it must stay first.
        manager.set_false(ConditionType::ConfigValid, "d", "", T1);

        let conditions = manager.to_list();
        let types: Vec<&str> = conditions
            .iter()
            .map(|condition| condition.condition_type.as_str())
            .collect();
        assert_eq!(types, ["ConfigValid", "ResourcesCreated", "WorkersReady"]);
    }

    #[test]
    fn from_conditions_skips_unknown_types_and_keeps_order() {
        let existing = vec![
            Condition {
                condition_type: "WorkersReady".to_owned(),
                status: ConditionStatus::True,
                reason: Some("AllUp".to_owned()),
                message: None,
                last_transition_time: Some(T0.to_owned()),
                extra_fields: Map::new(),
            },
            Condition {
                condition_type: "SomethingElse".to_owned(),
                status: ConditionStatus::True,
                reason: Some("x".to_owned()),
                message: None,
                last_transition_time: Some(T0.to_owned()),
                extra_fields: Map::new(),
            },
            Condition {
                condition_type: "ConfigValid".to_owned(),
                status: ConditionStatus::True,
                reason: Some("Valid".to_owned()),
                message: None,
                last_transition_time: Some(T0.to_owned()),
                extra_fields: Map::new(),
            },
        ];
        let manager = ConditionManager::from_conditions(&existing);
        let conditions = manager.to_list();
        let types: Vec<&str> = conditions
            .iter()
            .map(|condition| condition.condition_type.as_str())
            .collect();
        assert_eq!(types, ["WorkersReady", "ConfigValid"]);
        assert!(manager.is_true(ConditionType::WorkersReady));
    }

    #[test]
    fn get_reads_the_current_value_for_same_cycle_updates() {
        let mut manager = ConditionManager::new();
        assert!(manager.get(ConditionType::WorkersReady).is_none());
        manager.set_false(
            ConditionType::WorkersReady,
            "WorkersStarting",
            "waiting",
            T0,
        );
        assert_eq!(
            manager
                .get(ConditionType::WorkersReady)
                .and_then(|condition| condition.reason.as_deref()),
            Some("WorkersStarting")
        );
        // A later same-cycle write is what a reader must observe.
        manager.set_true(ConditionType::WorkersReady, "WorkersReady", "4 of 4", T0);
        let condition = manager.get(ConditionType::WorkersReady).expect("present");
        assert_eq!(condition.status, ConditionStatus::True);
        assert_eq!(condition.reason.as_deref(), Some("WorkersReady"));
    }

    #[test]
    fn externally_authored_condition_decodes_without_status_or_reason() {
        // A condition written by a third party may carry only a type. The
        // Python manager normalizes a missing status to "Unknown" and keeps
        // the rest as-is; failing the whole status read instead would break
        // reconcile on a resource this operator does not fully own.
        let raw = serde_json::json!([
            {"type": "WorkersReady", "lastTransitionTime": T0},
        ]);
        let conditions: Vec<Condition> =
            serde_json::from_value(raw).expect("a sparse condition must decode");
        assert_eq!(conditions[0].status, ConditionStatus::Unknown);
        assert_eq!(conditions[0].reason, None);
        assert_eq!(conditions[0].message, None);

        // "Unknown" is not "True", so a sparse condition must never read as met.
        let manager = ConditionManager::from_conditions(&conditions);
        assert!(!manager.is_true(ConditionType::WorkersReady));

        // Re-serializing keeps the absent fields absent, so a foreign
        // condition stays byte-stable across a reconcile.
        let encoded = serde_json::to_value(manager.to_list()).expect("serialize");
        assert_eq!(encoded[0]["status"], "Unknown");
        assert!(encoded[0].get("reason").is_none());
        assert!(encoded[0].get("message").is_none());
    }

    #[test]
    fn condition_serializes_with_camel_case_transition_time() {
        let mut manager = ConditionManager::new();
        manager.set_true(ConditionType::Complete, "ResultsStored", "done", T0);
        let encoded = serde_json::to_value(manager.to_list()).expect("serialize");
        assert_eq!(
            encoded[0],
            serde_json::json!({
                "type": "Complete",
                "status": "True",
                "reason": "ResultsStored",
                "message": "done",
                "lastTransitionTime": T0,
            })
        );
    }

    #[test]
    fn worker_aggregate_keys_normalize_to_crd_spelling() {
        assert_eq!(
            worker_aggregate_crd_key("router_connected"),
            "routerConnected"
        );
        assert_eq!(
            worker_aggregate_crd_key("routerConnected"),
            "routerConnected"
        );
        assert_eq!(worker_aggregate_crd_key("total_pods"), "totalPods");
        assert_eq!(worker_aggregate_crd_key("ready"), "ready");
        assert_eq!(worker_aggregate_crd_key("someFutureKey"), "someFutureKey");
    }

    #[test]
    fn from_status_skips_foreign_types_and_normalizes_absent_status() {
        let status = serde_json::json!({
            "phase": "Running",
            "conditions": [
                {"type": "WorkersReady", "status": "True", "reason": "AllUp",
                 "message": "32 of 32", "lastTransitionTime": T0},
                // A controller-authored type this build does not know: the
                // Python manager skips it, and so must this one.
                {"type": "ControllerObserved", "status": "True", "reason": "Heartbeat",
                 "message": "controller heartbeat observed", "lastTransitionTime": T0},
                // A known type with no `status`: normalized to Unknown, kept.
                {"type": "ConfigValid", "reason": "Valid", "lastTransitionTime": T0},
                // Not an object at all: skipped.
                "nonsense",
                // No `type`: skipped.
                {"status": "True"},
            ],
        });
        let manager = ConditionManager::from_status(Some(&status));
        let conditions = manager.to_list();
        let types: Vec<&str> = conditions
            .iter()
            .map(|condition| condition.condition_type.as_str())
            .collect();
        assert_eq!(
            types,
            ["WorkersReady", "ConfigValid"],
            "foreign and malformed entries are skipped; known types keep their order"
        );
        assert_eq!(conditions[1].status, ConditionStatus::Unknown);
        assert!(
            !manager.is_dirty(),
            "reading existing conditions is not itself a change"
        );
    }

    #[test]
    fn from_status_keeps_an_absent_transition_time_absent() {
        // The CRD does not require `lastTransitionTime`, and the Python manager
        // stores an externally authored condition as-is. Re-serializing it must
        // not invent the field.
        let status = serde_json::json!({
            "conditions": [{"type": "WorkersReady", "status": "True", "reason": "AllUp"}],
        });
        let manager = ConditionManager::from_status(Some(&status));
        let encoded = serde_json::to_value(manager.to_list()).expect("serialize");
        assert_eq!(
            encoded[0],
            serde_json::json!({
                "type": "WorkersReady",
                "status": "True",
                "reason": "AllUp",
            }),
            "an absent lastTransitionTime stays absent"
        );
    }

    #[test]
    fn from_status_tolerates_a_missing_or_malformed_conditions_field() {
        for status in [
            None,
            Some(serde_json::json!({})),
            Some(serde_json::json!({"conditions": null})),
            Some(serde_json::json!({"conditions": {"not": "a list"}})),
        ] {
            let manager = ConditionManager::from_status(status.as_ref());
            assert!(manager.is_empty());
        }
    }
}
