// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The staged `AIPerfJob` status patch builder.
//!
//! The faithful port of the Python `StatusBuilder`
//! (from the Python AIPerf operator), which every AIPerfJob handler
//! stages into before returning. The Python builder writes straight into a
//! `kopf.Patch`; this one stays pure and returns the `status` overlay as a
//! [`Value`], which the caller merges into the engine's patch. That keeps the
//! whole decision of *what* status to write testable without a cluster.
//!
//! # The two invariants
//!
//! 1. **Finalize exactly once, last.** Condition writes queue in the
//!    [`ConditionManager`] and reach the overlay only from [`StatusBuilder::finalize`].
//!    A handler that returns without finalizing silently drops every condition
//!    it set.
//! 2. **The manager is lossy, so the merge is mandatory.** [`ConditionManager`]
//!    skips condition types this build does not recognize, so the list
//!    `finalize` produces omits a foreign condition such as a controller's
//!    `ControllerObserved`. Replacing `status.conditions` with that list would
//!    delete it. Callers must merge the built list back over the live list by
//!    condition `type` — see `crate::operator::handlers::reconcile::status_merge`.
//!
//! # Clearing fields
//!
//! [`StatusBuilder::set_phase`] writes explicit `null` for `status.currentPhase`
//! and `status.subPhase` on a terminal phase, and [`StatusBuilder::set_error`]
//! writes explicit `null` to clear an error. Under RFC 7386 merge semantics a
//! `null` **deletes** the key. A serializer that skipped nulls would leave the
//! last in-flight values visible in `kubectl`'s `STAGE` column after the job
//! has already terminated.

use aiperf_core::kubernetes_contracts::status::{
    ConditionManager, ConditionStatus, ConditionType, Phase, worker_aggregate_crd_key,
};
use serde_json::{Map, Value};

/// Builds the `status` overlay one AIPerfJob handler cycle stages.
///
/// Construct from the live `status` so conditions set by an earlier cycle keep
/// their `lastTransitionTime` and their position in the list, then set what
/// this cycle learned, then [`finalize`](Self::finalize).
#[derive(Debug)]
pub struct StatusBuilder {
    status: Map<String, Value>,
    conditions: ConditionManager,
    preserve_failed_completion_time: Option<String>,
}

impl StatusBuilder {
    /// Start a builder, preserving the conditions already on the object.
    ///
    /// `existing_status` is the live `metadata`-sibling `status` object, or
    /// `None` for a resource that has none yet.
    #[must_use]
    pub fn new(existing_status: Option<&Value>) -> Self {
        Self {
            status: Map::new(),
            conditions: ConditionManager::from_status(existing_status),
            preserve_failed_completion_time: existing_status.and_then(|status| {
                (status.get("phase").and_then(Value::as_str) == Some("Failed"))
                    .then(|| status.get("completionTime")?.as_str().map(str::to_owned))
                    .flatten()
            }),
        }
    }

    /// The condition manager, for the condition writes this cycle makes.
    pub fn conditions_mut(&mut self) -> &mut ConditionManager {
        &mut self.conditions
    }

    /// Read a condition's current state.
    #[must_use]
    pub fn conditions(&self) -> &ConditionManager {
        &self.conditions
    }

    /// Set the job phase.
    ///
    /// On a terminal phase (`Completed`, `Failed`, `Cancelled`) this also
    /// writes explicit `null` for `status.currentPhase` and `status.subPhase`.
    /// Both are controller-authored and describe in-flight progress; once the
    /// job has terminated they are misleading, and `null` is what removes them.
    pub fn set_phase(&mut self, phase: Phase) -> &mut Self {
        self.status
            .insert("phase".to_owned(), Value::String(phase.as_str().to_owned()));
        if phase.is_terminal() {
            self.status.insert("currentPhase".to_owned(), Value::Null);
            self.status.insert("subPhase".to_owned(), Value::Null);
        }
        self
    }

    /// Set or clear the error message.
    ///
    /// `None` writes explicit `null`, which deletes the key — the Cancelled
    /// path uses this to drop an error left by an earlier cycle.
    pub fn set_error(&mut self, error: Option<&str>) -> &mut Self {
        self.status.insert(
            "error".to_owned(),
            match error {
                Some(error) => Value::String(error.to_owned()),
                None => Value::Null,
            },
        );
        self
    }

    /// Stamp `status.completionTime` with the tick's timestamp.
    ///
    /// `now` is the caller's clock reading in the operator's RFC 3339 format
    /// (`crate::operator::handlers::reconcile::timestamp::format_timestamp`), not a wall-clock read
    /// taken here: this crate is clock-free so every timestamp in a reconcile
    /// comes from the one injected clock.
    pub fn set_completion_time(&mut self, now: &str) -> &mut Self {
        if let Some(completion_time) = self.preserve_failed_completion_time.clone() {
            self.status
                .insert("completionTime".to_owned(), Value::String(completion_time));
            return self;
        }
        if self.status.get("phase").and_then(Value::as_str) == Some("Failed")
            && self.status.contains_key("completionTime")
        {
            return self;
        }
        self.status
            .insert("completionTime".to_owned(), Value::String(now.to_owned()));
        self
    }

    /// Set the worker snapshot, normalizing keys to their CR-facing spelling.
    ///
    /// Accepts either the controller's snake_case keys or the CR's camelCase
    /// ones; an unrecognized key passes through unchanged so a future
    /// controller field is not silently dropped.
    pub fn set_worker_aggregate_status(&mut self, workers: &Value) -> &mut Self {
        let mut normalized = Map::new();
        if let Some(entries) = workers.as_object() {
            for (key, value) in entries {
                normalized.insert(worker_aggregate_crd_key(key).to_owned(), value.clone());
            }
        }
        self.status
            .insert("workers".to_owned(), Value::Object(normalized));
        self
    }

    /// Set the two-key bootstrap estimate of worker counts.
    ///
    /// Only two of the nine `status.workers` keys, which is exactly what makes
    /// this write distinguishable from the controller's: the absence of
    /// `totalPods` is the marker that the controller has not taken the field
    /// over yet. Callers must gate on that so the two writers never both run in
    /// steady state.
    pub fn set_workers(&mut self, ready: i64, total: i64) -> &mut Self {
        let mut workers = Map::new();
        workers.insert("ready".to_owned(), Value::from(ready));
        workers.insert("total".to_owned(), Value::from(total));
        self.set_worker_aggregate_status(&Value::Object(workers))
    }

    /// Set the full results payload.
    pub fn set_results(&mut self, results: Value) -> &mut Self {
        self.status.insert("results".to_owned(), results);
        self
    }

    /// Set the absolute path of the run directory holding the results.
    pub fn set_results_path(&mut self, path: &str) -> &mut Self {
        self.status
            .insert("resultsPath".to_owned(), Value::String(path.to_owned()));
        self
    }

    /// Set the epoch key of the most recent successful run.
    ///
    /// Mirrors the on-disk `<ns>/<name>/<epoch>/` directory key onto the CR so
    /// `kubectl` consumers can pin the artifacts of one specific run.
    pub fn set_run_epoch(&mut self, epoch: i64) -> &mut Self {
        self.status
            .insert("runEpoch".to_owned(), Value::from(epoch));
        self
    }

    /// Set the curated metrics summary.
    pub fn set_summary(&mut self, summary: Value) -> &mut Self {
        self.status.insert("summary".to_owned(), summary);
        self
    }

    /// Stamp `status.observedGeneration`.
    ///
    /// Following the upstream Kubernetes convention this belongs on the
    /// success path only. Stamping it on an early-exit or error path tells
    /// `kubectl wait` and GitOps tooling that a still-failing spec was
    /// accepted.
    pub fn set_observed_generation(&mut self, generation: i64) -> &mut Self {
        self.status
            .insert("observedGeneration".to_owned(), Value::from(generation));
        self
    }

    /// The phase this cycle staged, if any.
    ///
    /// Reads the staged overlay, not the live status: it answers "did this
    /// cycle set a phase", which is what [`finalize`](Self::finalize) gates on.
    #[must_use]
    pub fn phase(&self) -> Option<&str> {
        self.status.get("phase").and_then(Value::as_str)
    }

    /// Merge a finalized staged status overlay into this builder's overlay.
    ///
    /// Ports `completion._merge_staged_status`: every non-`conditions` staged
    /// key replaces its counterpart, then conditions merge per condition
    /// `type` with the staged (terminal) values winning on conflict and
    /// first-seen order preserved — so a staged overlay regenerated from a
    /// stale status cannot drop conditions this builder's patch gained
    /// earlier in the tick, and foreign condition types survive verbatim.
    ///
    /// The staged conditions also fold into this builder's
    /// [`ConditionManager`] (per `type`, staged winning): the caller
    /// finalizes this builder after the merge, and the manager must see the
    /// staged `ResultsAvailable`/terminal state for the terminal-condition
    /// derivation to be idempotent rather than clobbering the merged list.
    pub fn merge_staged_overlay(&mut self, staged: Map<String, Value>) {
        let staged_conditions = staged.get("conditions").and_then(Value::as_array).cloned();
        crate::operator::handlers::reconcile::status_merge::merge_staged_status(
            &mut self.status,
            staged,
        );
        if let Some(conditions) = staged_conditions {
            self.conditions.merge_from_list(&conditions);
        }
    }

    /// Derive the terminal conditions and return the staged `status` overlay.
    ///
    /// Call this last. The overlay is a merge-patch fragment: apply it with
    /// merge semantics, so the `null`s it carries delete keys.
    ///
    /// Safe to call more than once, and the staged phase stays readable
    /// afterwards — a caller that finalizes and then asks [`Self::phase`] must
    /// not be told the cycle staged nothing.
    ///
    /// When the overlay already carries a `conditions` list — staged by a
    /// prior [`merge_staged_overlay`](Self::merge_staged_overlay) — the
    /// manager's list merges over it per condition `type` rather than
    /// replacing it, so foreign condition types the lossy manager cannot hold
    /// survive the finalize. Without a prior merge the manager's list is the
    /// whole list, exactly as before.
    ///
    /// `now` is the tick's timestamp, used only if deriving a terminal
    /// condition actually changes one.
    #[must_use]
    pub fn finalize(&mut self, now: &str) -> Value {
        self.derive_terminal_conditions(now);
        let conditions = self.conditions.to_list();
        if !conditions.is_empty() && self.conditions.is_dirty() {
            let mut staged = Map::new();
            staged.insert(
                "conditions".to_owned(),
                serde_json::to_value(conditions).unwrap_or(Value::Array(Vec::new())),
            );
            crate::operator::handlers::reconcile::status_merge::merge_staged_status(
                &mut self.status,
                staged,
            );
        }
        // Cloned rather than drained. A drain would make a second `finalize`
        // return an empty overlay while `phase()` silently became `None`, so a
        // caller that finalized the builder and then asked what phase it had
        // reached would get the wrong answer — and the natural caller shape is
        // exactly that: finalize inside a completion routine, then decide
        // whether to stamp `observedGeneration` from the phase it reached.
        Value::Object(self.status.clone())
    }

    /// Stamp `Complete` / `Failed` from the staged phase and `ResultsAvailable`.
    ///
    /// Skipped entirely when this cycle staged no phase, so a non-terminal
    /// reconcile cannot latch a terminal condition. On `Completed` the
    /// `Complete=True` stamp waits for `ResultsAvailable=True`, which protects
    /// against latching during the artifact-fetch window when the phase flips
    /// before the results are on disk. `Cancelled` clears both, matching
    /// `batchv1.Job`, which does not treat user cancellation as a failure.
    fn derive_terminal_conditions(&mut self, now: &str) {
        let Some(phase) = self.phase().map(str::to_owned) else {
            return;
        };
        if phase == Phase::Completed.as_str() {
            if self.conditions.is_true(ConditionType::ResultsAvailable) {
                self.conditions.set_condition(
                    ConditionType::Complete,
                    ConditionStatus::True,
                    "ResultsStored",
                    "Job completed and results stored",
                    now,
                );
                self.conditions.set_condition(
                    ConditionType::Failed,
                    ConditionStatus::False,
                    "JobCompleted",
                    "Job completed successfully",
                    now,
                );
            }
        } else if phase == Phase::Failed.as_str() {
            let message = self
                .status
                .get("error")
                .and_then(Value::as_str)
                .filter(|message| !message.is_empty())
                .unwrap_or("Job failed")
                .to_owned();
            self.conditions.set_condition(
                ConditionType::Failed,
                ConditionStatus::True,
                "JobFailed",
                &message,
                now,
            );
            self.conditions.set_condition(
                ConditionType::Complete,
                ConditionStatus::False,
                "JobFailed",
                "Job failed",
                now,
            );
        } else if phase == Phase::Cancelled.as_str() {
            self.conditions.set_condition(
                ConditionType::Complete,
                ConditionStatus::False,
                "JobCancelled",
                "Job cancelled by user",
                now,
            );
            self.conditions.set_condition(
                ConditionType::Failed,
                ConditionStatus::False,
                "JobCancelled",
                "Job cancelled by user",
                now,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const T0: &str = "2026-10-26T00:00:00Z";
    const T1: &str = "2026-10-26T00:01:00Z";

    #[test]
    fn a_terminal_phase_clears_the_controller_columns() {
        let mut builder = StatusBuilder::new(None);
        builder.set_phase(Phase::Failed).set_error(Some("boom"));
        let overlay = builder.finalize(T0);

        assert_eq!(overlay["phase"], json!("Failed"));
        assert_eq!(overlay["error"], json!("boom"));
        // Explicit nulls: under merge semantics these DELETE the keys, which is
        // what stops kubectl's STAGE column showing a stale in-flight value.
        assert_eq!(overlay["currentPhase"], Value::Null);
        assert_eq!(overlay["subPhase"], Value::Null);
    }

    #[test]
    fn a_non_terminal_phase_leaves_the_controller_columns_alone() {
        let mut builder = StatusBuilder::new(None);
        builder.set_phase(Phase::Running);
        let overlay = builder.finalize(T0);
        assert_eq!(overlay["phase"], json!("Running"));
        assert!(
            !overlay
                .as_object()
                .expect("object")
                .contains_key("currentPhase")
        );
        assert!(
            !overlay
                .as_object()
                .expect("object")
                .contains_key("subPhase")
        );
    }

    #[test]
    fn clearing_an_error_writes_an_explicit_null() {
        let mut builder = StatusBuilder::new(None);
        builder.set_error(None);
        let overlay = builder.finalize(T0);
        assert_eq!(overlay["error"], Value::Null);
        assert!(overlay.as_object().expect("object").contains_key("error"));
    }

    #[test]
    fn completed_latches_only_once_results_are_available() {
        // Phase flips to Completed but results are not on disk yet: no latch.
        let mut builder = StatusBuilder::new(None);
        builder.set_phase(Phase::Completed);
        let overlay = builder.finalize(T0);
        assert!(overlay.get("conditions").is_none());

        // With ResultsAvailable=True, both terminal conditions are derived.
        let existing = json!({
            "conditions": [
                {"type": "ResultsAvailable", "status": "True", "reason": "ResultsStored",
                 "message": "3 result files stored", "lastTransitionTime": T0},
            ],
        });
        let mut builder = StatusBuilder::new(Some(&existing));
        builder.set_phase(Phase::Completed);
        let overlay = builder.finalize(T1);
        let conditions = overlay["conditions"].as_array().expect("list");
        let by_type: Vec<(&str, &str)> = conditions
            .iter()
            .map(|condition| {
                (
                    condition["type"].as_str().expect("type"),
                    condition["status"].as_str().expect("status"),
                )
            })
            .collect();
        assert_eq!(
            by_type,
            [
                ("ResultsAvailable", "True"),
                ("Complete", "True"),
                ("Failed", "False"),
            ]
        );
        let complete = &conditions[1];
        assert_eq!(complete["reason"], json!("ResultsStored"));
        assert_eq!(
            complete["message"],
            json!("Job completed and results stored")
        );
        assert_eq!(complete["lastTransitionTime"], json!(T1));
    }

    #[test]
    fn failed_uses_the_staged_error_as_the_condition_message() {
        let mut builder = StatusBuilder::new(None);
        builder
            .set_phase(Phase::Failed)
            .set_error(Some("Job timed out after 600s (limit: 600s)"));
        let overlay = builder.finalize(T0);
        let conditions = overlay["conditions"].as_array().expect("list");
        assert_eq!(conditions[0]["type"], json!("Failed"));
        assert_eq!(conditions[0]["status"], json!("True"));
        assert_eq!(conditions[0]["reason"], json!("JobFailed"));
        assert_eq!(
            conditions[0]["message"],
            json!("Job timed out after 600s (limit: 600s)")
        );
        assert_eq!(conditions[1]["type"], json!("Complete"));
        assert_eq!(conditions[1]["status"], json!("False"));
    }

    #[test]
    fn failed_without_an_error_falls_back_to_the_generic_message() {
        let mut builder = StatusBuilder::new(None);
        builder.set_phase(Phase::Failed);
        let overlay = builder.finalize(T0);
        assert_eq!(overlay["conditions"][0]["message"], json!("Job failed"));
    }

    #[test]
    fn failed_with_an_empty_error_falls_back_to_the_generic_message() {
        // Python's `status.get("error") or "Job failed"`
        // treats `""` as falsy, so an empty error must not produce an empty
        // Failed condition message.
        let mut builder = StatusBuilder::new(None);
        builder.set_error(Some("")).set_phase(Phase::Failed);
        let overlay = builder.finalize(T0);
        assert_eq!(overlay["conditions"][0]["type"], json!("Failed"));
        assert_eq!(overlay["conditions"][0]["message"], json!("Job failed"));
    }

    #[test]
    fn cancelled_clears_both_terminal_conditions() {
        let existing = json!({
            "conditions": [
                {"type": "Complete", "status": "True", "reason": "ResultsStored",
                 "message": "done", "lastTransitionTime": T0},
            ],
        });
        let mut builder = StatusBuilder::new(Some(&existing));
        builder.set_phase(Phase::Cancelled).set_error(None);
        let overlay = builder.finalize(T1);
        let conditions = overlay["conditions"].as_array().expect("list");
        assert_eq!(conditions[0]["type"], json!("Complete"));
        assert_eq!(conditions[0]["status"], json!("False"));
        assert_eq!(conditions[0]["reason"], json!("JobCancelled"));
        assert_eq!(conditions[1]["type"], json!("Failed"));
        assert_eq!(conditions[1]["status"], json!("False"));
        // The transition time moved because the status changed.
        assert_eq!(conditions[0]["lastTransitionTime"], json!(T1));
    }

    #[test]
    fn an_unchanged_condition_keeps_its_transition_time_and_position() {
        let existing = json!({
            "conditions": [
                {"type": "ConfigValid", "status": "True", "reason": "NativeMaterialized",
                 "message": "Native Config-v2 materialization passed", "lastTransitionTime": T0},
                {"type": "EndpointReachable", "status": "True", "reason": "EndpointReachable",
                 "message": "reached", "lastTransitionTime": T0},
            ],
        });
        let mut builder = StatusBuilder::new(Some(&existing));
        builder.conditions_mut().set_condition(
            ConditionType::ConfigValid,
            ConditionStatus::True,
            "NativeMaterialized",
            "Native Config-v2 materialization passed",
            T1,
        );
        let overlay = builder.finalize(T1);
        let conditions = overlay["conditions"].as_array().expect("list");
        assert_eq!(conditions[0]["type"], json!("ConfigValid"));
        assert_eq!(
            conditions[0]["lastTransitionTime"],
            json!(T0),
            "an unchanged status must not move the transition time"
        );
        assert_eq!(conditions[1]["type"], json!("EndpointReachable"));
    }

    #[test]
    fn no_conditions_means_no_conditions_key() {
        let mut builder = StatusBuilder::new(None);
        builder.set_phase(Phase::Pending);
        let overlay = builder.finalize(T0);
        assert!(
            !overlay
                .as_object()
                .expect("object")
                .contains_key("conditions"),
            "an empty condition list must not replace the live one"
        );
    }

    #[test]
    fn worker_keys_normalize_to_the_cr_spelling() {
        let mut builder = StatusBuilder::new(None);
        builder.set_worker_aggregate_status(&json!({
            "ready": 3,
            "total": 4,
            "router_connected": 2,
            "readyPods": 3,
            "someFutureKey": 1,
        }));
        let overlay = builder.finalize(T0);
        assert_eq!(
            overlay["workers"],
            json!({
                "ready": 3,
                "total": 4,
                "routerConnected": 2,
                "readyPods": 3,
                "someFutureKey": 1,
            })
        );
    }

    #[test]
    fn the_bootstrap_worker_write_has_no_total_pods_marker() {
        let mut builder = StatusBuilder::new(None);
        builder.set_workers(0, 4);
        let overlay = builder.finalize(T0);
        assert_eq!(overlay["workers"], json!({"ready": 0, "total": 4}));
        assert!(
            !overlay["workers"]
                .as_object()
                .expect("object")
                .contains_key("totalPods"),
            "the absent totalPods is the marker that the controller has not taken the field over"
        );
    }

    #[test]
    fn the_fluent_chain_stages_every_field_it_promises() {
        let mut builder = StatusBuilder::new(None);
        builder
            .set_phase(Phase::Running)
            .set_observed_generation(7)
            .set_results_path("/data/ns/job/1760000000000000")
            .set_run_epoch(1_760_000_000_000_000)
            .set_summary(json!({"total_requests": 10}))
            .set_results(json!({"metrics": {"x": 1}}))
            .set_completion_time(T0);
        let overlay = builder.finalize(T0);
        assert_eq!(overlay["observedGeneration"], json!(7));
        assert_eq!(
            overlay["resultsPath"],
            json!("/data/ns/job/1760000000000000")
        );
        assert_eq!(overlay["runEpoch"], json!(1_760_000_000_000_000_i64));
        assert_eq!(overlay["summary"], json!({"total_requests": 10}));
        assert_eq!(overlay["results"], json!({"metrics": {"x": 1}}));
        assert_eq!(overlay["completionTime"], json!(T0));
    }

    #[test]
    fn the_phase_survives_finalize_and_a_second_finalize() {
        // The natural caller shape is: finalize inside a completion routine,
        // then decide whether to stamp `observedGeneration` from the phase it
        // reached. A draining `finalize` would make that read `None`.
        let mut builder = StatusBuilder::new(None);
        builder.set_phase(Phase::Completed);
        let first = builder.finalize(T0);
        assert_eq!(
            builder.phase(),
            Some("Completed"),
            "the staged phase must stay readable after finalize"
        );
        let second = builder.finalize(T0);
        assert_eq!(
            first, second,
            "a second finalize must return the same overlay, not an empty one"
        );
    }

    #[test]
    fn failed_completion_time_is_immutable() {
        let mut builder = StatusBuilder::new(None);
        builder.set_phase(Phase::Failed).set_completion_time(T0);
        builder.set_completion_time(T1);
        assert_eq!(builder.finalize(T1)["completionTime"], json!(T0));

        let existing = json!({"phase": "Failed", "completionTime": T0});
        let mut monitor_cycle = StatusBuilder::new(Some(&existing));
        monitor_cycle.set_completion_time(T1);
        assert_eq!(monitor_cycle.finalize(T1)["completionTime"], json!(T0));
    }

    #[test]
    fn phase_reports_only_what_this_cycle_staged() {
        let existing = json!({"phase": "Running"});
        let builder = StatusBuilder::new(Some(&existing));
        assert_eq!(
            builder.phase(),
            None,
            "the live phase is not a staged phase; finalize must not latch on it"
        );
    }
}
