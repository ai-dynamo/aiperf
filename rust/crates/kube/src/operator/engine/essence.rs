// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The diff-base essence: kopf's `last-handled-configuration` persistence.
//!
//! Ports the observable behavior of kopf's `AnnotationsDiffBaseStorage`
//! (`kopf._cogs.configs.diffbase` + `conventions`): the "essence" of an
//! object — the meaningful fields tracked for change detection — is stored
//! in the `kopf.zalando.org/last-handled-configuration` annotation as a
//! compact JSON document with a trailing newline, and read back on the next
//! cycle to compute the field diff that drives update/field handlers.
//!
//! Essence construction is exactly kopf's `DiffBaseStorage.build`: drop
//! `apiVersion`/`kind`/`metadata`/`status`, cherry-pick `metadata.labels`
//! and `metadata.annotations` back (minus kopf-operator annotations and
//! `kubectl.kubernetes.io/last-applied-configuration`), restore the handler
//! field paths (`extra_fields` — so `status.*` field-watchers see their
//! field), drop empty stanzas, then drop the configured ignored fields (the
//! AIPerf operator ignores `spec.inlineRecords`).
//!
//! Member order matters for byte parity with the Python operator: the
//! essence preserves the incoming body's member order (this crate depends on
//! serde_json's `preserve_order`), matching Python dict insertion order for
//! the same wire bytes.

use std::collections::BTreeSet;

use base64::Engine as _;
use serde_json::Value;

use crate::operator::engine::json_paths::{self, FieldPath};

/// The annotation prefix kopf persists state under.
pub const KOPF_PREFIX: &str = "kopf.zalando.org";

/// The diff-base annotation key (name part, before prefixing).
pub const LAST_HANDLED_KEY: &str = "last-handled-configuration";

/// The marker name kopf operators brand their prefix with; any prefix
/// carrying it is treated as kopf-managed and excluded from the essence.
pub const KOPF_MANAGED_MARKER: &str = "kopf-managed";

/// kubectl's own state annotation, likewise excluded from the essence.
pub const KUBECTL_LAST_APPLIED: &str = "kubectl.kubernetes.io/last-applied-configuration";

/// kopf's `_cogs.configs.conventions.StorageKeyFormingConvention` name-part
/// budget: Kubernetes annotation *names* are limited to 63 characters.
const ANNOTATION_NAME_MAX: usize = 63;

/// kopf's V1 key budget applied to the whole key including the prefix.
const V1_KEY_MAX: usize = 63;

/// The full diff-base annotation key for an unmarked body.
#[must_use]
#[cfg(any(test, feature = "test-util"))]
pub fn last_handled_annotation() -> String {
    format!("{KOPF_PREFIX}/{LAST_HANDLED_KEY}")
}

/// kopf's `CollisionEvadingConvention.mark_key`: a ReplicaSet owned by a
/// Deployment gets its keys suffixed so annotations propagated down by
/// Kubernetes do not alias the parent's state.
#[must_use]
pub fn mark_key(key: &str, body: &Value) -> String {
    let is_deployment_replica_set = body.get("kind").and_then(Value::as_str) == Some("ReplicaSet")
        && json_paths::resolve(body, &json_paths::parse_field("metadata.ownerReferences"))
            .and_then(Value::as_array)
            .is_some_and(|owners| {
                owners
                    .iter()
                    .any(|owner| owner.get("kind").and_then(Value::as_str) == Some("Deployment"))
            });
    if is_deployment_replica_set {
        format!("{key}-ofDRS")
    } else {
        key.to_owned()
    }
}

/// kopf's `make_safe_key`: K8s-unsafe characters in the name part.
fn make_safe_key(key: &str) -> String {
    key.replace('/', ".").replace(['<', '>'], "_")
}

/// kopf's `make_suffix`: `-` + base64(blake2b-4(key)) with the alternate
/// alphabet (`-` for `+`, `.` for `/`), trailing `=`, `-`, `.` stripped.
fn make_suffix(key: &str) -> String {
    use blake2::Digest as _;
    // BLAKE2b with a 4-byte digest (`hashlib.blake2b(digest_size=4)`); the
    // output size is a type parameter, so no runtime size check can fail.
    let digest = blake2::Blake2b::<blake2::digest::consts::U4>::digest(key.as_bytes());
    let standard = base64::engine::general_purpose::STANDARD.encode(digest);
    let alnums: String = standard
        .chars()
        .map(|c| match c {
            '+' => '-',
            '/' => '.',
            other => other,
        })
        .collect();
    format!("-{alnums}")
        .trim_end_matches(['=', '-', '.'])
        .to_owned()
}

/// kopf's `make_v2_key`: the 63-char budget applies to the name part only.
fn make_v2_key(prefix: &str, key: &str) -> String {
    let prefix = if prefix.is_empty() {
        String::new()
    } else {
        format!("{prefix}/")
    };
    let suffix = if key.chars().count() > ANNOTATION_NAME_MAX {
        make_suffix(key)
    } else {
        String::new()
    };
    let key_limit = ANNOTATION_NAME_MAX.saturating_sub(suffix.chars().count());
    let safe_key = make_safe_key(key);
    let truncated: String = safe_key.chars().take(key_limit).collect();
    format!("{prefix}{truncated}{suffix}")
}

/// kopf's `make_v1_key`: the 63-char budget covers prefix + name. The tighter
/// form is still written for rollback safety: a downgraded peer that only
/// reads v1 keys must keep finding the annotation.
fn make_v1_key(prefix: &str, key: &str) -> String {
    let safe_key = make_safe_key(key);
    let prefix = if prefix.is_empty() {
        String::new()
    } else {
        format!("{prefix}/")
    };
    let budget = V1_KEY_MAX.saturating_sub(prefix.chars().count());
    let suffix = if safe_key.chars().count() <= budget {
        String::new()
    } else {
        make_suffix(&safe_key)
    };
    let keep = budget.saturating_sub(suffix.chars().count());
    let truncated: String = safe_key.chars().take(keep).collect();
    format!("{prefix}{truncated}{suffix}")
}

/// kopf's `make_keys` (v1 mode on): the V2 key plus the V1 key when it
/// differs — both are written, V2 first; reads prefer V2.
#[must_use]
pub fn make_storage_keys(key: &str, body: &Value) -> Vec<String> {
    let key = mark_key(key, body);
    let v2 = make_v2_key(KOPF_PREFIX, &key);
    let v1 = make_v1_key(KOPF_PREFIX, &key);
    if v1 == v2 { vec![v2] } else { vec![v2, v1] }
}

/// kopf's `StorageKeyMarkingConvention._detect_marked_prefixes`: prefixes of
/// annotations managed by any kopf-based operator.
#[must_use]
pub fn detect_marked_prefixes(keys: &serde_json::Map<String, Value>) -> BTreeSet<String> {
    let mut prefixes = BTreeSet::new();
    for key in keys.keys() {
        let Some((prefix, name)) = key.split_once('/') else {
            continue;
        };
        if name == KOPF_MANAGED_MARKER
            || prefix == KOPF_PREFIX
            || prefix.ends_with(&format!(".{KOPF_PREFIX}"))
        {
            prefixes.insert(prefix.to_owned());
        }
    }
    prefixes
}

/// kopf's `StorageStanzaCleaner.remove_empty_stanzas`.
pub fn remove_empty_stanzas(essence: &mut Value) {
    if let Some(metadata) = essence.get_mut("metadata").and_then(Value::as_object_mut) {
        if metadata
            .get("annotations")
            .is_some_and(|a| a.as_object().is_some_and(serde_json::Map::is_empty))
        {
            metadata.remove("annotations");
        }
        if metadata
            .get("labels")
            .is_some_and(|l| l.as_object().is_some_and(serde_json::Map::is_empty))
        {
            metadata.remove("labels");
        }
    }
    if essence
        .get("metadata")
        .is_some_and(|m| m.as_object().is_some_and(serde_json::Map::is_empty))
    {
        essence.as_object_mut().map(|m| m.remove("metadata"));
    }
    if essence
        .get("status")
        .is_some_and(|s| s.as_object().is_some_and(serde_json::Map::is_empty))
    {
        essence.as_object_mut().map(|m| m.remove("status"));
    }
}

/// kopf's `DiffBaseStorage.build` + `AnnotationsDiffBaseStorage.build`.
///
/// `extra_fields` are the field-watcher paths restored from the body even
/// though they live under the dropped `status`/`metadata` stanzas;
/// `ignored_fields` are removed last (the AIPerf operator passes
/// `["spec.inlineRecords"]`).
#[must_use]
pub fn build_essence(
    body: &Value,
    extra_fields: &[FieldPath],
    ignored_fields: &[FieldPath],
) -> Value {
    let mut essence = body.clone();
    if let Some(map) = essence.as_object_mut() {
        map.remove("apiVersion");
        map.remove("kind");
        map.remove("metadata");
        map.remove("status");
    }
    json_paths::cherrypick(
        body,
        &mut essence,
        &[
            json_paths::parse_field("metadata.labels"),
            json_paths::parse_field("metadata.annotations"),
        ],
    );

    // Drop other kopf operators' annotations and kubectl's state annotation.
    let marked = essence
        .get("metadata")
        .and_then(|m| m.get("annotations"))
        .and_then(Value::as_object)
        .map(detect_marked_prefixes)
        .unwrap_or_default();
    if let Some(annotations) = essence
        .get_mut("metadata")
        .and_then(|m| m.get_mut("annotations"))
        .and_then(Value::as_object_mut)
    {
        let keys: Vec<String> = annotations.keys().cloned().collect();
        for key in keys {
            let kopf_managed = marked
                .iter()
                .any(|prefix| key.starts_with(&format!("{prefix}/")));
            if kopf_managed || key == KUBECTL_LAST_APPLIED {
                annotations.remove(&key);
            }
        }
    }

    json_paths::cherrypick(body, &mut essence, extra_fields);
    remove_empty_stanzas(&mut essence);

    for ignored in ignored_fields {
        json_paths::remove(&mut essence, ignored);
    }

    // The storage's own keys must not diff against themselves.
    let own_keys: BTreeSet<String> = make_storage_keys(LAST_HANDLED_KEY, body)
        .into_iter()
        .collect();
    if let Some(annotations) = essence
        .get_mut("metadata")
        .and_then(|m| m.get_mut("annotations"))
        .and_then(Value::as_object_mut)
    {
        for key in &own_keys {
            annotations.remove(key);
        }
    }
    remove_empty_stanzas(&mut essence);
    essence
}

/// Why a stored diff-base annotation could not be read back.
#[derive(Debug, thiserror::Error)]
#[error("stored last-handled-configuration annotation is not valid JSON")]
pub struct EssenceParseError;

/// kopf's `AnnotationsDiffBaseStorage.fetch`: the first present storage key
/// wins; a corrupt annotation is an error (kopf lets `json.loads` raise,
/// which throttles the handling cycle rather than silently re-creating).
pub fn fetch_essence(body: &Value) -> Result<Option<Value>, EssenceParseError> {
    for key in make_storage_keys(LAST_HANDLED_KEY, body) {
        let encoded = json_paths::resolve(
            body,
            &json_paths::path_of(&["metadata", "annotations", &key]),
        )
        .and_then(Value::as_str);
        if let Some(encoded) = encoded {
            let decoded: Value = serde_json::from_str(encoded).map_err(|_| EssenceParseError)?;
            if !decoded.is_null() {
                return Ok(Some(decoded));
            }
        }
    }
    Ok(None)
}

/// The exact serialized form kopf writes: compact JSON (no spaces) plus a
/// trailing newline (for `kubectl` presentation, same as kubectl's own).
#[must_use]
pub fn encode_essence(essence: &Value) -> String {
    let mut encoded = essence.to_string();
    encoded.push('\n');
    encoded
}

/// Write the essence into the patch's annotation overlay, under every
/// storage key (V2 + V1 when they differ). Mirrors
/// `AnnotationsDiffBaseStorage.store`; the `kopf.zalando.org` prefix needs
/// no `kopf-managed` marker (kopf only marks non-`kopf.*` prefixes).
pub fn store_essence(overlay: &mut Value, body: &Value, essence: &Value) {
    let encoded = encode_essence(essence);
    for key in make_storage_keys(LAST_HANDLED_KEY, body) {
        json_paths::ensure(
            overlay,
            &json_paths::path_of(&["metadata", "annotations", &key]),
            Value::String(encoded.clone()),
        );
    }
}

/// kopf's `SmartProgressStorage.clear` on an essence: remove the kopf-owned
/// annotations and the `status.kopf.progress` stanza so the framework's own
/// bookkeeping never diffs as a content change.
pub fn clear_progress_state(essence: &mut Value) {
    if let Some(annotations) = essence
        .get_mut("metadata")
        .and_then(|m| m.get_mut("annotations"))
        .and_then(Value::as_object_mut)
    {
        let keys: Vec<String> = annotations
            .keys()
            .filter(|key| key.starts_with(&format!("{KOPF_PREFIX}/")))
            .cloned()
            .collect();
        for key in keys {
            annotations.remove(&key);
        }
    }
    json_paths::remove(essence, &json_paths::parse_field("status.kopf.progress"));
    remove_empty_stanzas(essence);
}

/// Python `==` for JSON values: dicts compare order-insensitively, lists
/// element-wise, and integers equal their integral floats (`1 == 1.0`).
///
/// Deliberate divergence: Python's `True == 1` is `True` (bool subclasses
/// int); here booleans never equal numbers. No Kubernetes API field is
/// typed ambiguously between the two, and the apiserver round-trips them
/// distinctly, so the Python quirk is unobservable on real objects.
#[must_use]
pub fn json_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, value)| b.get(key).is_some_and(|other| json_equal(value, other)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| json_equal(x, y))
        }
        (Value::Number(a), Value::Number(b)) => numbers_equal(a, b),
        _ => a == b,
    }
}

fn numbers_equal(a: &serde_json::Number, b: &serde_json::Number) -> bool {
    if a == b {
        return true;
    }
    // Python int/float coercion: integral floats equal their integers.
    let as_f64 = |n: &serde_json::Number| -> Option<f64> { n.as_f64().filter(|v| v.is_finite()) };
    match (
        a.as_i64()
            .or_else(|| a.as_u64().and_then(|v| i64::try_from(v).ok())),
        b.as_i64()
            .or_else(|| b.as_u64().and_then(|v| i64::try_from(v).ok())),
    ) {
        (Some(a), Some(b)) => a == b,
        _ => as_f64(a).zip(as_f64(b)).is_some_and(|(a, b)| a == b),
    }
}

/// One kopf `DiffItem`: an add/change/remove at a field path.
#[derive(Clone, Debug, PartialEq)]
pub struct DiffItem {
    /// The change kind (`add`/`change`/`remove`).
    pub op: DiffOp,
    /// The dotted field path (empty = document root).
    pub path: FieldPath,
    /// The old value (`Null` for additions).
    pub old: Value,
    /// The new value (`Null` for removals).
    pub new: Value,
}

/// kopf's `DiffOperation`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiffOp {
    /// Field added.
    Add,
    /// Field changed.
    Change,
    /// Field removed.
    Remove,
}

/// kopf's `Diff`: an ordered list of items.
pub type Diff = Vec<DiffItem>;

/// kopf's `diffs.diff` with `DiffScope.FULL` over optional essences
/// (`None` = absent). Lists compare as whole values (never recursed into).
#[must_use]
pub fn diff(old: Option<&Value>, new: Option<&Value>) -> Diff {
    let mut out = Vec::new();
    diff_iter(old, new, &mut Vec::new(), &mut out);
    out
}

fn diff_iter(a: Option<&Value>, b: Option<&Value>, path: &mut FieldPath, out: &mut Diff) {
    match (a, b) {
        (None, None) => {}
        (Some(a), Some(b)) if json_equal(a, b) => {}
        (None, Some(b)) => out.push(DiffItem {
            op: DiffOp::Add,
            path: path.clone(),
            old: Value::Null,
            new: b.clone(),
        }),
        (Some(a), None) => out.push(DiffItem {
            op: DiffOp::Remove,
            path: path.clone(),
            old: a.clone(),
            new: Value::Null,
        }),
        (Some(Value::Object(a)), Some(Value::Object(b))) => {
            let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for key in keys {
                path.push(key.clone());
                diff_iter(a.get(key), b.get(key), path, out);
                path.pop();
            }
        }
        (Some(a), Some(b)) => out.push(DiffItem {
            op: DiffOp::Change,
            path: path.clone(),
            old: a.clone(),
            new: b.clone(),
        }),
        // (None, None) and the equal case returned above.
    }
}

/// kopf's `diffs.reduce`: retranslate a diff to a sub-path — items below
/// the path keep their tail; an item exactly at the path re-expands into
/// the sub-diff of its values.
#[must_use]
pub fn reduce(diff: &Diff, path: &[String]) -> Diff {
    let mut out = Vec::new();
    for item in diff {
        if path.is_empty() {
            // A root-field reduce keeps every item as-is.
            out.push(item.clone());
        } else if item.path.len() >= path.len() && item.path[..path.len()] == path[..] {
            // The diff-field is at or below the path: keep the tail.
            out.push(DiffItem {
                op: item.op,
                path: item.path[path.len()..].to_vec(),
                old: item.old.clone(),
                new: item.new.clone(),
            });
        } else if item.path.len() < path.len() && path[..item.path.len()] == item.path[..] {
            // The diff-field is strictly above the path: re-diff the tails.
            let tail = &path[item.path.len()..];
            let old_tail = json_paths::resolve(&item.old, tail).cloned();
            let new_tail = json_paths::resolve(&item.new, tail).cloned();
            diff_iter(
                old_tail.as_ref(),
                new_tail.as_ref(),
                &mut Vec::new(),
                &mut out,
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn body() -> Value {
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {
                "name": "bench",
                "namespace": "aiperf",
                "uid": "1234",
                "resourceVersion": "99",
                "labels": {"app": "aiperf"},
                "annotations": {
                    "kopf.zalando.org/last-handled-configuration": "{\"spec\":{}}",
                    "example.com/note": "kept",
                },
            },
            "spec": {"benchmark": {"endpoint": {"urls": ["http://x"]}}, "inlineRecords": {"a": 1}},
            "status": {"phase": "Running"},
        })
    }

    #[test]
    fn essence_drops_system_fields_ignored_fields_and_kopf_annotations() {
        let extra = [json_paths::parse_field("status.phase")];
        let ignored = [json_paths::parse_field("spec.inlineRecords")];
        let essence = build_essence(&body(), &extra, &ignored);
        assert_eq!(
            essence,
            json!({
                "spec": {"benchmark": {"endpoint": {"urls": ["http://x"]}}},
                "metadata": {"labels": {"app": "aiperf"}, "annotations": {"example.com/note": "kept"}},
                "status": {"phase": "Running"},
            })
        );
    }

    #[test]
    fn essence_round_trips_through_the_annotation() {
        let body = body();
        let extra = [json_paths::parse_field("status.phase")];
        let ignored = [json_paths::parse_field("spec.inlineRecords")];
        let essence = build_essence(&body, &extra, &ignored);
        let mut overlay = json!({});
        store_essence(&mut overlay, &body, &essence);
        let key = last_handled_annotation();
        let encoded = overlay
            .pointer(&format!("/metadata/annotations/{}", key.replace('/', "~1")))
            .and_then(Value::as_str)
            .expect("annotation written");
        assert!(encoded.ends_with('\n'));
        let mut stored_body = body.clone();
        json_paths::ensure(
            &mut stored_body,
            &json_paths::path_of(&["metadata", "annotations", &key]),
            Value::String(encoded.to_owned()),
        );
        let fetched = fetch_essence(&stored_body).expect("annotation parses");
        assert_eq!(fetched.as_ref(), Some(&essence));
    }

    #[test]
    fn clear_progress_state_removes_kopf_annotations_and_status_kopf() {
        let mut essence = json!({
            "metadata": {"annotations": {"kopf.zalando.org/handler1": "{}", "example.com/x": "y"}},
            "status": {"kopf": {"progress": {"handler1": {}}}, "phase": "Running"},
        });
        clear_progress_state(&mut essence);
        // kopf's remove_empty_stanzas drops only wholly-empty stanzas; an
        // emptied `status.kopf` object remains in the essence.
        assert_eq!(
            essence,
            json!({"metadata": {"annotations": {"example.com/x": "y"}}, "status": {"kopf": {}, "phase": "Running"}})
        );
    }

    #[test]
    fn key_suffix_uses_blake2b4_with_the_alternate_alphabet() {
        // Python: base64.b64encode(hashlib.blake2b(key, digest_size=4).digest(),
        // altchars=b'-.') with trailing '=-. ' stripped from '-...'.
        let suffix = make_suffix("x".repeat(100).as_str());
        // hashlib.blake2b(b"x" * 100, digest_size=4) -> b64 "AqgtMg==".
        assert_eq!(suffix, "-AqgtMg");
        assert!(suffix.starts_with('-'));
        assert!(!suffix.ends_with(['=', '-', '.']));
        // Short keys carry no suffix in either key form.
        assert_eq!(
            make_storage_keys("last-handled-configuration", &json!({"kind": "AIPerfJob"})),
            vec!["kopf.zalando.org/last-handled-configuration"]
        );
    }

    #[test]
    fn long_keys_get_v1_and_v2_forms() {
        let long_key = "on_aiperfsweep_aggregation_complete/status.aggregation.phase";
        let keys = make_storage_keys(long_key, &json!({"kind": "AIPerfJob"}));
        assert_eq!(keys.len(), 2, "v1 and v2 differ for long keys: {keys:?}");
        assert_eq!(
            keys[0],
            format!("kopf.zalando.org/{}", long_key.replace('/', "."))
        );
        assert!(
            keys[1].chars().count() <= 63,
            "v1 keys fit the whole-key budget"
        );
    }

    #[test]
    fn replica_set_of_deployment_marks_keys() {
        let rs = json!({
            "kind": "ReplicaSet",
            "metadata": {"ownerReferences": [{"kind": "Deployment", "name": "d"}]},
        });
        assert_eq!(
            mark_key("last-handled-configuration", &rs),
            "last-handled-configuration-ofDRS"
        );
        assert_eq!(
            mark_key("last-handled-configuration", &json!({"kind": "AIPerfJob"})),
            "last-handled-configuration"
        );
    }

    #[test]
    fn diff_detects_add_change_remove_and_list_wholesale() {
        let old = json!({"a": 1, "b": [1, 2], "c": {"d": "x"}});
        let new = json!({"a": 1, "b": [1], "e": true});
        let diff = diff(Some(&old), Some(&new));
        let rendered: Vec<(DiffOp, String)> = diff
            .iter()
            .map(|item| (item.op, json_paths::dotted(&item.path)))
            .collect();
        assert_eq!(
            rendered,
            vec![
                (DiffOp::Change, "b".to_owned()),
                (DiffOp::Remove, "c".to_owned()),
                (DiffOp::Add, "e".to_owned()),
            ]
        );
    }

    #[test]
    fn diff_treats_integral_floats_as_equal_like_python() {
        let old = json!({"a": 1});
        let new = json!({"a": 1.0});
        assert!(diff(Some(&old), Some(&new)).is_empty());
        assert!(!diff(Some(&json!({"a": true})), Some(&json!({"a": 1}))).is_empty());
    }

    #[test]
    fn reduce_retranslates_to_a_sub_path() {
        let old = json!({"status": {"aggregation": {"phase": "Running"}}});
        let new = json!({"status": {"aggregation": {"phase": "Complete"}}});
        let full = diff(Some(&old), Some(&new));
        let reduced = reduce(&full, &json_paths::parse_field("status.aggregation.phase"));
        assert_eq!(
            reduced,
            vec![DiffItem {
                op: DiffOp::Change,
                path: vec![],
                old: json!("Running"),
                new: json!("Complete"),
            }]
        );
    }
}
