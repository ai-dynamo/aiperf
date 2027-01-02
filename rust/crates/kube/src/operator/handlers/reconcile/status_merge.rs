// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Staged-status merge and event-patch rebase over raw status documents.
//!
//! Ports `monitor._rebase_event_status_patch` and
//! `completion._merge_staged_status`. Both merge conditions per `type` so a
//! staged patch regenerated from a stale status cannot drop conditions the
//! live CR gained in the meantime — including foreign condition types this
//! operator does not know (the controller's `ControllerObserved`, GitOps
//! tooling), which are carried through verbatim.
//!
//! The merge operates on untyped `serde_json` documents rather than
//! `aiperf_core::kubernetes_contracts::status::ConditionManager` for exactly that
//! reason: `ConditionManager::from_conditions` intentionally skips types
//! this build does not recognize, while the rebase contract requires
//! preserving them. The typed manager remains the owner of
//! operator-authored condition state upstream of this merge.
//!
//! Python keys condition maps by the raw `type` value; this port keys by
//! `Option<String>` (non-string, non-absent `type` values collapse to one
//! slot instead of each keeping their own — a shape no condition writer
//! produces). Non-object condition entries are dropped in the merge loops,
//! as in Python.

use std::collections::HashMap;

use crate::operator::http::progress_models::SystemState;
use serde_json::{Map, Value};

/// The conditions of a status document, as a list.
fn condition_list(status: Option<&Value>) -> Option<&[Value]> {
    status
        .and_then(Value::as_object)
        .and_then(|s| s.get("conditions"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
}

/// The string `type` member of a condition entry.
fn condition_type(condition: &Value) -> Option<&str> {
    condition.get("type").and_then(Value::as_str)
}

/// Rebase one event's changed condition types onto the live status.
///
/// Mirrors `monitor._rebase_event_status_patch`: the result starts as a copy
/// of the staged patch; its `conditions` are then rebuilt as the LIVE
/// condition list (order preserved), with each entry replaced by its staged
/// counterpart only when that type actually changed relative to the status
/// the staged patch was built from (`base_status`), followed by any changed
/// staged types the live list does not carry, in staged order. A type whose
/// staged value equals its base value keeps the LIVE version, so concurrent
/// writers' updates to untouched conditions survive the rebase. When the
/// staged patch has no condition list, the staged patch is returned
/// unmodified.
#[must_use]
pub fn rebase_event_status_patch(
    base_status: &Value,
    staged_status: &Map<String, Value>,
    live_body: &Value,
) -> Map<String, Value> {
    let mut rebased = staged_status.clone();
    let Some(staged_conditions) = staged_status.get("conditions").and_then(Value::as_array) else {
        return rebased;
    };

    // Last occurrence of a duplicated type wins, as in the Python dict
    // comprehensions over the condition lists.
    let base_by_type: HashMap<&str, &Value> = condition_list(Some(base_status))
        .into_iter()
        .flatten()
        .filter(|c| c.is_object())
        .filter_map(|c| Some((condition_type(c)?, c)))
        .collect();
    let staged_by_type: HashMap<&str, &Value> = staged_conditions
        .iter()
        .filter(|c| c.is_object())
        .filter_map(|c| Some((condition_type(c)?, c)))
        .collect();
    let mut remaining: HashMap<&str, Value> = staged_by_type
        .iter()
        .filter(|(condition_type, condition)| base_by_type.get(*condition_type) != Some(condition))
        .map(|(condition_type, condition)| (*condition_type, (*condition).clone()))
        .collect();

    let mut conditions: Vec<Value> = Vec::new();
    for condition in condition_list(live_body.get("status"))
        .into_iter()
        .flatten()
    {
        if !condition.is_object() {
            continue;
        }
        let replacement = condition_type(condition).and_then(|t| remaining.remove(t));
        conditions.push(replacement.unwrap_or_else(|| condition.clone()));
    }
    for condition in staged_conditions {
        if !condition.is_object() {
            continue;
        }
        if let Some(replacement) = condition_type(condition).and_then(|t| remaining.remove(t)) {
            conditions.push(replacement);
        }
    }
    rebased.insert("conditions".to_owned(), Value::Array(conditions));
    rebased
}

/// Enforce the forward-only `status.subPhase` contract against the live
/// object a patch is about to be committed over.
///
/// The monitor tick decides whether to stage a controller-reported state by
/// comparing it with the timer's cached snapshot
/// (`stage_controller_progress_metadata`). That snapshot is watch-backed, not
/// a fresh API read, so it can lag the live object: the watch delivery may
/// not have arrived when the tick built its staged patch. The resource-version
/// fence is obtained *after* that decision, so it cannot stop the patch from
/// regressing the field — the candidate has to be rechecked here, against the
/// same live body the fence was read from.
///
/// A staged `subPhase` ranked below the live value is dropped, so the patch
/// leaves the live field untouched. An unrecognized live value carries no
/// rank and does not suppress the staged write, matching the floor rule in
/// `stage_controller_progress_metadata`.
pub fn drop_regressed_sub_phase(patch: &mut Map<String, Value>, live_body: &Value) {
    let Some(staged) = patch
        .get("subPhase")
        .and_then(Value::as_str)
        .and_then(SystemState::from_wire)
    else {
        return;
    };
    let live = live_body
        .get("status")
        .and_then(|status| status.get("subPhase"))
        .and_then(Value::as_str)
        .and_then(SystemState::from_wire);
    if live.is_some_and(|live| staged.rank() < live.rank()) {
        patch.remove("subPhase");
    }
}

/// Merge a staged status patch into a target patch without losing
/// conditions.
///
/// Mirrors `completion._merge_staged_status`: every non-`conditions` staged
/// key replaces its target counterpart, then conditions merge per condition
/// `type` with the staged (terminal) values winning on conflict and
/// first-seen order preserved across the existing list followed by the
/// staged list. When the staged patch carries no `conditions` key, the
/// target's are left alone; when the target's `conditions` are absent,
/// empty, or not a list, the staged value replaces them wholesale.
pub fn merge_staged_status(
    target_patch_status: &mut Map<String, Value>,
    staged_status: Map<String, Value>,
) {
    let mut staged = staged_status;
    let staged_conditions = staged.remove("conditions");
    for (key, value) in staged {
        target_patch_status.insert(key, value);
    }
    let Some(staged_conditions) = staged_conditions else {
        return;
    };
    let existing = match target_patch_status.get("conditions") {
        Some(Value::Array(existing)) if !existing.is_empty() => existing.clone(),
        _ => {
            target_patch_status.insert("conditions".to_owned(), staged_conditions);
            return;
        }
    };
    let staged_list = match &staged_conditions {
        Value::Array(list) => list.clone(),
        // Python crashes unpacking a non-list here; degrade to "no staged
        // conditions" rather than panic in a reconcile loop.
        _ => Vec::new(),
    };
    let mut indices: HashMap<Option<String>, usize> = HashMap::new();
    let mut merged: Vec<Value> = Vec::new();
    for condition in existing.iter().chain(staged_list.iter()) {
        if !condition.is_object() {
            continue;
        }
        let key = condition_type(condition).map(str::to_owned);
        match indices.get(&key) {
            Some(&index) => merged[index] = condition.clone(),
            None => {
                indices.insert(key, merged.len());
                merged.push(condition.clone());
            }
        }
    }
    target_patch_status.insert("conditions".to_owned(), Value::Array(merged));
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn condition(condition_type: &str, status: &str, reason: &str) -> Value {
        json!({
            "type": condition_type,
            "status": status,
            "reason": reason,
            "message": format!("{reason} message"),
            "lastTransitionTime": "2026-10-26T03:00:00Z",
        })
    }

    #[test]
    fn rebase_replaces_changed_types_and_preserves_foreign_verbatim() {
        let base_status = json!({
            "phase": "Running",
            "conditions": [
                condition("WorkersReady", "True", "WorkersReady"),
                condition("ResultsAvailable", "False", "Pending"),
            ],
        });
        // Staged from base: WorkersReady flipped, ResultsAvailable untouched,
        // and a new Complete condition appended.
        let mut staged = json!({
            "phase": "Failed",
            "startupIssue": {"fingerprint": "ImagePull:p:c"},
            "conditions": [
                condition("WorkersReady", "False", "PodStartupBlocked"),
                condition("ResultsAvailable", "False", "Pending"),
                condition("Complete", "False", "JobFailed"),
            ],
        })
        .as_object()
        .expect("object")
        .clone();
        // The live CR moved on: a foreign condition arrived, ResultsAvailable
        // changed under us, and the operator's own list was reordered.
        let live_body = json!({
            "status": {
                "phase": "Running",
                "conditions": [
                    condition("ControllerObserved", "True", "Heartbeat"),
                    condition("WorkersReady", "True", "WorkersReady"),
                    condition("ResultsAvailable", "False", "Draining"),
                ],
            },
        });
        let rebased = rebase_event_status_patch(&base_status, &staged, &live_body);
        // Non-condition staged keys carry through.
        assert_eq!(rebased.get("phase"), Some(&json!("Failed")));
        assert_eq!(
            rebased.get("startupIssue"),
            Some(&json!({"fingerprint": "ImagePull:p:c"}))
        );
        let conditions = rebased
            .get("conditions")
            .and_then(Value::as_array)
            .expect("conditions list");
        // Foreign type preserved verbatim, live order kept, the changed type
        // replaced, the untouched type keeping its LIVE value, and the new
        // staged type appended.
        assert_eq!(conditions.len(), 4);
        assert_eq!(
            conditions[0],
            condition("ControllerObserved", "True", "Heartbeat")
        );
        assert_eq!(
            conditions[1],
            condition("WorkersReady", "False", "PodStartupBlocked")
        );
        assert_eq!(
            conditions[2],
            condition("ResultsAvailable", "False", "Draining")
        );
        assert_eq!(conditions[3], condition("Complete", "False", "JobFailed"));

        // A second rebase of the same staged patch onto the same live body
        // is idempotent.
        let rebased_twice = rebase_event_status_patch(&base_status, &staged, &live_body);
        assert_eq!(rebased, rebased_twice);

        // Without staged conditions the staged patch is returned unmodified.
        staged.remove("conditions");
        let rebased = rebase_event_status_patch(&base_status, &staged, &live_body);
        assert_eq!(rebased.get("conditions"), None);
        assert_eq!(rebased.get("phase"), Some(&json!("Failed")));
    }

    #[test]
    fn rebase_without_live_conditions_appends_the_changed_staged_ones() {
        let base_status =
            json!({"conditions": [condition("WorkersReady", "True", "WorkersReady")]});
        let staged = json!({
            "conditions": [
                condition("WorkersReady", "False", "PodStartupBlocked"),
                condition("BenchmarkRunning", "True", "CompletedBeforeMonitor"),
                "not-a-condition",
            ],
        })
        .as_object()
        .expect("object")
        .clone();
        let live_body = json!({"status": {}});
        let rebased = rebase_event_status_patch(&base_status, &staged, &live_body);
        assert_eq!(
            rebased.get("conditions"),
            Some(&json!([
                condition("WorkersReady", "False", "PodStartupBlocked"),
                condition("BenchmarkRunning", "True", "CompletedBeforeMonitor"),
            ]))
        );
    }

    #[test]
    fn drop_regressed_sub_phase_keeps_the_live_value() {
        // Staged below live: dropped, so the patch leaves the live field alone.
        let mut patch = json!({"subPhase": "profiling", "phase": "Running"})
            .as_object()
            .expect("object")
            .clone();
        drop_regressed_sub_phase(&mut patch, &json!({"status": {"subPhase": "processing"}}));
        assert_eq!(patch.get("subPhase"), None);
        assert_eq!(patch.get("phase"), Some(&json!("Running")));

        // Equal or forward: kept, so the patch is idempotent / advances.
        for (staged, live) in [("processing", "processing"), ("stopping", "processing")] {
            let mut patch = json!({"subPhase": staged})
                .as_object()
                .expect("object")
                .clone();
            drop_regressed_sub_phase(&mut patch, &json!({"status": {"subPhase": live}}));
            assert_eq!(patch.get("subPhase"), Some(&json!(staged)));
        }

        // An unrecognized live value carries no rank and cannot suppress the
        // staged write; an absent live value likewise.
        for live in [
            json!({"status": {"subPhase": "teleporting"}}),
            json!({"status": {}}),
        ] {
            let mut patch = json!({"subPhase": "ready"})
                .as_object()
                .expect("object")
                .clone();
            drop_regressed_sub_phase(&mut patch, &live);
            assert_eq!(patch.get("subPhase"), Some(&json!("ready")));
        }
    }

    #[test]
    fn merge_staged_status_merges_per_type_with_staged_winning() {
        let mut target = json!({
            "phase": "Running",
            "workers": {"ready": 2, "total": 4},
            "conditions": [
                condition("WorkersReady", "False", "WorkersStarting"),
                condition("ControllerObserved", "True", "Heartbeat"),
            ],
        })
        .as_object()
        .expect("object")
        .clone();
        let staged = json!({
            "phase": "Completed",
            "resultsPath": "/data/ns/job/123",
            "conditions": [
                condition("ResultsAvailable", "True", "ResultsStored"),
                condition("WorkersReady", "True", "CompletedBeforeMonitor"),
                condition("Complete", "True", "ResultsStored"),
            ],
        })
        .as_object()
        .expect("object")
        .clone();
        merge_staged_status(&mut target, staged);
        assert_eq!(target.get("phase"), Some(&json!("Completed")));
        assert_eq!(target.get("resultsPath"), Some(&json!("/data/ns/job/123")));
        assert_eq!(
            target.get("workers"),
            Some(&json!({"ready": 2, "total": 4}))
        );
        let conditions = target
            .get("conditions")
            .and_then(Value::as_array)
            .expect("conditions list");
        // Existing order first, staged-only types appended; the foreign
        // condition survives; WorkersReady takes the staged value.
        assert_eq!(conditions.len(), 4);
        assert_eq!(
            conditions[0],
            condition("WorkersReady", "True", "CompletedBeforeMonitor")
        );
        assert_eq!(
            conditions[1],
            condition("ControllerObserved", "True", "Heartbeat")
        );
        assert_eq!(
            conditions[2],
            condition("ResultsAvailable", "True", "ResultsStored")
        );
        assert_eq!(
            conditions[3],
            condition("Complete", "True", "ResultsStored")
        );
    }

    #[test]
    fn manager_round_trip_preserves_extensions_when_staged_entry_wins() {
        use aiperf_core::kubernetes_contracts::status::{ConditionManager, ConditionType};

        let status = json!({
            "conditions": [{
                "type": "WorkersReady", "status": "True", "reason": "AllUp",
                "observedGeneration": 17,
                "gitops.example.com/details": {"source": "external"},
            }],
        });
        let mut manager = ConditionManager::from_status(Some(&status));
        manager.set_true(
            ConditionType::Complete,
            "ResultsStored",
            "done",
            "2026-10-26T03:00:00Z",
        );
        let staged_conditions = serde_json::to_value(manager.to_list()).expect("serialize");
        let staged = Map::from_iter([("conditions".to_owned(), staged_conditions)]);
        let mut target = status.as_object().expect("object").clone();
        merge_staged_status(&mut target, staged);
        assert_eq!(target["conditions"][0], status["conditions"][0]);
        assert_eq!(target["conditions"][1]["type"], "Complete");
    }

    #[test]
    fn merge_staged_status_handles_absent_or_empty_condition_lists() {
        // No staged conditions key: only the plain update applies.
        let mut target = json!({
            "conditions": [condition("WorkersReady", "False", "WorkersStarting")],
        })
        .as_object()
        .expect("object")
        .clone();
        merge_staged_status(
            &mut target,
            json!({"phase": "Failed"})
                .as_object()
                .expect("object")
                .clone(),
        );
        assert_eq!(target.get("phase"), Some(&json!("Failed")));
        assert_eq!(
            target.get("conditions"),
            Some(&json!([condition(
                "WorkersReady",
                "False",
                "WorkersStarting"
            )]))
        );

        // Existing conditions absent or empty: the staged value wins wholesale.
        for existing in [
            json!({}),
            json!({"conditions": []}),
            json!({"conditions": null}),
        ] {
            let mut target = existing.as_object().expect("object").clone();
            merge_staged_status(
                &mut target,
                json!({"conditions": [condition("Complete", "True", "ResultsStored")]})
                    .as_object()
                    .expect("object")
                    .clone(),
            );
            assert_eq!(
                target.get("conditions"),
                Some(&json!([condition("Complete", "True", "ResultsStored")]))
            );
        }
    }

    #[test]
    fn merge_staged_status_drops_non_object_entries_like_python() {
        let mut target = json!({
            "conditions": [
                "not-a-condition",
                condition("WorkersReady", "False", "WorkersStarting"),
            ],
        })
        .as_object()
        .expect("object")
        .clone();
        merge_staged_status(
            &mut target,
            json!({"conditions": [condition("Complete", "True", "ResultsStored"), 7]})
                .as_object()
                .expect("object")
                .clone(),
        );
        assert_eq!(
            target.get("conditions"),
            Some(&json!([
                condition("WorkersReady", "False", "WorkersStarting"),
                condition("Complete", "True", "ResultsStored"),
            ]))
        );
    }
}
