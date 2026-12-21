// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The patch object handlers write into, and its application plan.
//!
//! Ports kopf's `patches.Patch` + `_cogs.clients.patching.patch_obj`:
//! handlers accumulate a sparse merge overlay (`patch.status[...]`,
//! `patch.metadata.annotations[...]`, ...), while finalizer changes are
//! deferred whole-body transforms. Application order, per cycle:
//!
//! 1. UID/resourceVersion-guarded status publication;
//! 2. UID/resourceVersion-guarded main-resource merge, including progress and
//!    diff-base checkpoints, only after status succeeds;
//! 3. deferred finalizer transforms under the same guards.
//!
//! A sparse overlay keeps RFC 7386 semantics, rendered as RFC 6902 operations
//! against the latest body. Conflicts retain the logical batch for replay before
//! any handler runs again; neither an annotation-only checkpoint nor a lost
//! terminal publication is considered a successful transition.
//!
//! Kopf renders finalizer transforms through a generic JSON diff; the only
//! transforms this engine supports are the finalizer add/remove operations
//! themselves, so the equivalent ops are generated directly (add at the end
//! index, remove all occurrences, remove the key when it becomes empty).
//! The applied result — and the optimistic-concurrency guard — are
//! identical.

use serde_json::{Map, Value, json};

use crate::operator::engine::json_paths::{self, FieldPath};

/// A deferred whole-body transform (kopf's `patch.fns`): finalizer changes,
/// rendered to a guarded JSON patch at apply time.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FinalizerOp {
    /// Append the finalizer to `metadata.finalizers` if absent.
    Block(String),
    /// Remove every occurrence of the finalizer; remove the list when empty.
    Allow(String),
}

/// A sparse merge overlay plus deferred transforms.
///
/// `null` values in the overlay delete keys (RFC 7386 merge semantics),
/// matching kopf's `patch.status["x"] = None` removal idiom.
#[derive(Clone, Debug)]
pub struct Patch {
    /// The sparse merge overlay (`metadata`/`spec`/`status`/... sub-objects).
    /// Always an object (possibly empty).
    pub overlay: Value,
    /// Deferred finalizer transforms, applied as a guarded JSON patch.
    pub fns: Vec<FinalizerOp>,
    /// An explicit identity precondition supplied by a handler after its read.
    /// Every write is also bound to the callback's `incarnation_uid` below.
    pub fence_uid: Option<String>,
    /// The callback incarnation to which the entire logical batch belongs.
    /// RV guards are rebuilt from the latest same-incarnation body on replay.
    pub incarnation_uid: Option<String>,
    /// Runtime-only checkpoint: retain the complete logical overlay, but never
    /// resend status that already succeeded over a newer monitor observation.
    pub(crate) status_published: bool,
}

impl Default for Patch {
    fn default() -> Self {
        Self {
            overlay: Value::Object(Map::new()),
            fns: Vec::new(),
            fence_uid: None,
            incarnation_uid: None,
            status_published: false,
        }
    }
}

impl Patch {
    /// An empty patch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether nothing is accumulated (kopf's `bool(patch)`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fns.is_empty() && self.overlay.as_object().is_none_or(Map::is_empty)
    }

    /// Write a value at a dotted path of the overlay (`Null` deletes the key
    /// on merge).
    pub fn set(&mut self, path: &FieldPath, value: Value) {
        json_paths::ensure(&mut self.overlay, path, value);
    }

    /// `patch.status[key] = value`.
    pub fn set_status(&mut self, key: &str, value: Value) {
        self.status_published = false;
        self.set(&json_paths::parse_field(&format!("status.{key}")), value);
    }

    /// `patch.metadata.annotations[key] = value`. The annotation key is a
    /// single path segment (it contains dots itself).
    pub fn set_annotation(&mut self, key: &str, value: Value) {
        self.set(
            &json_paths::path_of(&["metadata", "annotations", key]),
            value,
        );
    }

    /// Queue the finalizer (kopf's `finalizers.block_deletion`).
    pub fn block_deletion(&mut self, finalizer: &str) {
        self.fns.push(FinalizerOp::Block(finalizer.to_owned()));
    }

    /// Release the finalizer (kopf's `finalizers.allow_deletion`).
    pub fn allow_deletion(&mut self, finalizer: &str) {
        self.fns.push(FinalizerOp::Allow(finalizer.to_owned()));
    }

    /// Split the overlay into the main-resource merge and the status
    /// subresource merge, per kopf's `patch_obj`.
    #[must_use]
    pub fn split_overlay(&self) -> (Option<Value>, Option<Value>) {
        let mut body = match &self.overlay {
            Value::Object(map) => map.clone(),
            _ => Map::new(),
        };
        let status = body.remove("status");
        let body = if body.is_empty() {
            None
        } else {
            Some(Value::Object(body))
        };
        (body, status)
    }

    /// Bind every body/status/finalizer write to the expected CR incarnation.
    pub fn fence_on_uid(&mut self, uid: &str) {
        self.fence_uid = Some(uid.to_owned());
    }

    /// Render RFC 7386 semantics against a snapshot under identity and version
    /// tests. The version test makes parent creation and null deletion safe:
    /// a stale snapshot must be rebuilt rather than overwrite a rival write.
    #[must_use]
    pub fn fenced_merge_ops(body: &Value, overlay: &Value, uid: &str) -> Vec<Value> {
        let mut merged = body.clone();
        json_patch::merge(&mut merged, overlay);
        Self::guarded_ops(body, uid, diff_as_json_patch(body, &merged))
    }

    /// Guard actual mutations only. An identical replay issues no request:
    /// test-only status patches can be rejected by admission despite no change.
    pub(crate) fn guarded_ops(body: &Value, uid: &str, mutations: Vec<Value>) -> Vec<Value> {
        if mutations.is_empty() {
            return mutations;
        }
        let mut ops = vec![
            json!({"op": "test", "path": "/metadata/uid", "value": uid}),
            json!({"op": "test", "path": "/metadata/resourceVersion",
                "value": body.pointer("/metadata/resourceVersion").cloned().unwrap_or(Value::Null)}),
        ];
        ops.extend(mutations);
        ops
    }

    /// Render the deferred finalizer transforms as JSON-patch ops against
    /// the freshest known body (post-merge). Returns `None` when the
    /// transforms are no-ops — e.g. the finalizer is already present.
    ///
    /// The ops are NOT prefixed with the resourceVersion test here; the
    /// applier adds it so the guard binds the exact response it applied.
    #[must_use]
    pub fn finalizer_ops(&self, fresh_body: &Value) -> Vec<Value> {
        let mut working = fresh_body.clone();
        for op in &self.fns {
            match op {
                FinalizerOp::Block(finalizer) => {
                    let metadata = working
                        .as_object_mut()
                        .map(|m| {
                            m.entry("metadata".to_owned())
                                .or_insert_with(|| Value::Object(Map::new()))
                        })
                        .and_then(Value::as_object_mut);
                    if let Some(metadata) = metadata {
                        let finalizers = metadata
                            .entry("finalizers".to_owned())
                            .or_insert_with(|| Value::Array(Vec::new()));
                        if let Value::Array(list) = finalizers
                            && !list.iter().any(|f| f.as_str() == Some(finalizer))
                        {
                            list.push(Value::String(finalizer.clone()));
                        }
                    }
                }
                FinalizerOp::Allow(finalizer) => {
                    if let Some(metadata) =
                        working.get_mut("metadata").and_then(Value::as_object_mut)
                    {
                        let emptied =
                            if let Some(Value::Array(list)) = metadata.get_mut("finalizers") {
                                list.retain(|f| f.as_str() != Some(finalizer));
                                list.is_empty()
                            } else {
                                false
                            };
                        if emptied {
                            metadata.remove("finalizers");
                        }
                    }
                }
            }
        }
        diff_as_json_patch(fresh_body, &working)
    }
}

/// Render the difference between two bodies as JSON-patch ops, restricted to
/// the shapes finalizer transforms produce: object member add/remove/replace
/// and array replace. (kopf uses `jsonpatch.from_diff`; for finalizer-only
/// transforms the op-level difference is limited to list encoding — a whole
/// list `replace` here vs per-index ops there — with identical results.)
fn diff_as_json_patch(before: &Value, after: &Value) -> Vec<Value> {
    fn escape(segment: &str) -> String {
        segment.replace('~', "~0").replace('/', "~1")
    }
    fn walk(before: &Value, after: &Value, path: &str, ops: &mut Vec<Value>) {
        match (before, after) {
            (Value::Object(a), Value::Object(b)) => {
                for key in a
                    .keys()
                    .chain(b.keys())
                    .collect::<std::collections::BTreeSet<_>>()
                {
                    let child = format!("{path}/{}", escape(key));
                    match (a.get(key), b.get(key)) {
                        (None, Some(new)) => ops.push(serde_json::json!({
                            "op": "add", "path": child, "value": new,
                        })),
                        (Some(_), None) => ops.push(serde_json::json!({
                            "op": "remove", "path": child,
                        })),
                        (Some(old), Some(new)) => walk(old, new, &child, ops),
                        (None, None) => {}
                    }
                }
            }
            _ if !crate::operator::engine::essence::json_equal(before, after) => {
                ops.push(serde_json::json!({
                    "op": "replace", "path": path, "value": after,
                }))
            }
            _ => {}
        }
    }
    let mut ops = Vec::new();
    walk(before, after, "", &mut ops);
    ops
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn overlay_splits_body_and_status() {
        let mut patch = Patch::new();
        patch.set_status("phase", json!("Running"));
        patch.set_annotation("aiperf.nvidia.com/x", json!("1"));
        patch.set(&json_paths::parse_field("spec.cancel"), Value::Bool(true));
        let (body, status) = patch.split_overlay();
        assert_eq!(
            body,
            Some(json!({
                "metadata": {"annotations": {"aiperf.nvidia.com/x": "1"}},
                "spec": {"cancel": true},
            }))
        );
        assert_eq!(status, Some(json!({"phase": "Running"})));
    }

    #[test]
    fn block_then_allow_finalizer_round_trips() {
        let body = json!({"metadata": {"name": "x"}});
        let mut patch = Patch::new();
        patch.block_deletion("aiperf.nvidia.com/finalizer");
        let ops = patch.finalizer_ops(&body);
        assert_eq!(
            ops,
            vec![json!({
                "op": "add",
                "path": "/metadata/finalizers",
                "value": ["aiperf.nvidia.com/finalizer"],
            })]
        );

        let with_finalizer =
            json!({"metadata": {"name": "x", "finalizers": ["aiperf.nvidia.com/finalizer"]}});
        let mut patch = Patch::new();
        patch.allow_deletion("aiperf.nvidia.com/finalizer");
        let ops = patch.finalizer_ops(&with_finalizer);
        assert_eq!(
            ops,
            vec![json!({"op": "remove", "path": "/metadata/finalizers"})]
        );
    }

    #[test]
    fn redundant_finalizer_ops_are_no_ops() {
        let body = json!({"metadata": {"finalizers": ["aiperf.nvidia.com/finalizer"]}});
        let mut patch = Patch::new();
        patch.block_deletion("aiperf.nvidia.com/finalizer");
        assert!(patch.finalizer_ops(&body).is_empty());
    }

    #[test]
    fn null_overlay_values_delete_on_merge() {
        // RFC 7386: a null overlay value removes the key. The overlay itself
        // carries the null through for the merge patch to interpret.
        let mut patch = Patch::new();
        patch.set_status("startupIssue", Value::Null);
        let (_, status) = patch.split_overlay();
        assert_eq!(status, Some(json!({"startupIssue": null})));
    }
}

#[cfg(test)]
mod uid_fence_tests {
    use super::*;
    use serde_json::json;

    fn apply(body: &Value, overlay: &Value, uid: &str) -> Result<Value, json_patch::PatchError> {
        let ops = Patch::fenced_merge_ops(body, overlay, uid);
        let ops: json_patch::Patch = serde_json::from_value(json!(ops)).unwrap();
        let mut target = body.clone();
        json_patch::patch(&mut target, &ops)?;
        Ok(target)
    }

    #[test]
    fn no_status_creation_and_null_cleanup_preserve_merge_semantics() {
        for status in [
            None,
            Some(json!({"phase":"Running", "currentPhase":"profile"})),
        ] {
            let mut body = json!({"metadata":{"uid":"uid-1", "resourceVersion":"1"}});
            if let Some(status) = status {
                body["status"] = status;
            }
            let result = apply(
                &body,
                &json!({"status":{"phase":"Cancelled", "currentPhase":null}}),
                "uid-1",
            )
            .unwrap();
            assert_eq!(result["status"]["phase"], "Cancelled");
            assert!(result["status"].get("currentPhase").is_none());
        }
    }

    #[test]
    fn body_annotation_write_rejects_a_replacement_before_any_mutation() {
        let body = json!({"metadata":{"uid":"old", "resourceVersion":"1"}});
        let ops = Patch::fenced_merge_ops(
            &body,
            &json!({"metadata":{"annotations":{"cancel":"true"}}}),
            "old",
        );
        assert_eq!(
            ops[0],
            json!({"op":"test", "path":"/metadata/uid", "value":"old"})
        );
        let mut replacement = json!({"metadata":{"uid":"new", "resourceVersion":"1"}});
        let before = replacement.clone();
        let ops: json_patch::Patch = serde_json::from_value(json!(ops)).unwrap();
        assert!(json_patch::patch(&mut replacement, &ops).is_err());
        assert_eq!(replacement, before);
    }

    #[test]
    fn identical_status_replay_has_no_test_only_operations() {
        let body = json!({
            "metadata": {"uid": "uid-1", "resourceVersion": "7"},
            "status": {"observedGeneration": 2},
        });
        assert!(
            Patch::fenced_merge_ops(
                &body,
                &json!({"status": {"observedGeneration": 2}}),
                "uid-1",
            )
            .is_empty()
        );
    }

    #[test]
    fn pending_status_paths_cover_the_full_document_and_missing_parent() {
        let patch = Patch {
            overlay: json!({"status": {"observedGeneration": 2}}),
            fence_uid: Some("uid-1".to_owned()),
            ..Patch::default()
        };
        let body = json!({
            "metadata": {"uid": "uid-1", "resourceVersion": "7"},
            "status": {},
        });
        let ops = Patch::fenced_merge_ops(&body, &patch.overlay, "uid-1");
        assert_eq!(ops[0]["path"], json!("/metadata/uid"));
        assert_eq!(ops[1]["path"], json!("/metadata/resourceVersion"));
        assert!(
            ops.iter()
                .any(|op| op["path"] == "/status/observedGeneration")
        );

        let without_status = json!({"metadata": {"uid": "uid-1", "resourceVersion": "7"}});
        let ops = Patch::fenced_merge_ops(&without_status, &patch.overlay, "uid-1");
        assert!(
            ops.iter()
                .any(|op| { op["path"] == "/status" && op["op"] == "add" })
        );
        assert!(!ops.iter().any(|op| op["path"] == ""));
    }
}
