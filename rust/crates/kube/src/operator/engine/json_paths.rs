// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dotted field-path navigation over unstructured Kubernetes bodies.
//!
//! A port of the parts of `kopf._cogs.structs.dicts` the reconcile machinery
//! uses: `parse_field`, `resolve`, `cherrypick`, `remove`, and `ensure`.
//! Field specs are dot-separated; a segment that parses as a non-negative
//! integer indexes into a JSON array, anything else indexes an object.
//! Absence is `None` — kopf's `default=None` resolution — so a missing
//! intermediate and a JSON `null` both read as absent, matching
//! `dicts.resolve(..., default=None)` semantics (a present `null` resolves
//! to `None` there too).

use serde_json::Value;

/// A parsed dotted field path (`spec.template.containers.0.image`).
pub type FieldPath = Vec<String>;

/// Parse kopf's dotted field spec (`spec.cancel`, `status.aggregation.phase`).
///
/// kopf's `dicts.parse_field` splits on `.` with no escaping; an empty spec
/// yields an empty path (the document root).
#[must_use]
pub fn parse_field(spec: &str) -> FieldPath {
    if spec.is_empty() {
        return Vec::new();
    }
    spec.split('.').map(str::to_owned).collect()
}

/// Dotted form of a parsed path, as used in kopf's handler-id suffixes.
#[must_use]
pub fn dotted(path: &[String]) -> String {
    path.join(".")
}

/// A path from raw segments, WITHOUT dot-splitting — for keys that contain
/// dots themselves (annotation keys like `kopf.zalando.org/<name>` are a
/// single path segment; kopf passes list paths through `dicts` un-split).
#[must_use]
pub fn path_of(segments: &[&str]) -> FieldPath {
    segments.iter().map(|s| (*s).to_owned()).collect()
}

fn segment<'a>(value: &'a Value, segment: &str) -> Option<&'a Value> {
    match value {
        Value::Object(map) => map.get(segment),
        Value::Array(items) => segment
            .parse::<usize>()
            .ok()
            .and_then(|index| items.get(index)),
        _ => None,
    }
}

fn segment_mut<'a>(value: &'a mut Value, segment: &str) -> Option<&'a mut Value> {
    match value {
        Value::Object(map) => map.get_mut(segment),
        Value::Array(items) => segment
            .parse::<usize>()
            .ok()
            .and_then(|index| items.get_mut(index)),
        _ => None,
    }
}

/// Resolve a path, returning `None` when any segment is absent or the
/// container shapes mismatch — kopf's `resolve(..., default=None)`.
#[must_use]
pub fn resolve<'a>(value: &'a Value, path: &[String]) -> Option<&'a Value> {
    let mut current = value;
    for segment in path {
        current = self::segment(current, segment)?;
    }
    Some(current)
}

/// Deep-copy every present field of `fields` from `src` into `dst`,
/// creating intermediate objects — kopf's `dicts.cherrypick`.
pub fn cherrypick(src: &Value, dst: &mut Value, fields: &[FieldPath]) {
    for field in fields {
        if let Some(value) = resolve(src, field) {
            ensure(dst, field, value.clone());
        }
    }
}

/// Set `path` to `value`, creating intermediate objects as needed — kopf's
/// `dicts.ensure` for object paths (list indices beyond the current length
/// extend with `null`, as Python's list assignment through `ensure` does).
pub fn ensure(container: &mut Value, path: &[String], value: Value) {
    let Some((last, parents)) = path.split_last() else {
        *container = value;
        return;
    };
    let mut current = container;
    for segment in parents {
        // A mismatched intermediate (a scalar or list where an object is
        // needed) is replaced: kopf's ensure would raise TypeError on a
        // non-container, but every path this engine writes is operator-owned,
        // so a mismatch is a fresh write in practice.
        let is_numeric = segment.parse::<usize>().is_ok();
        if is_numeric {
            if !current.is_array() {
                *current = Value::Array(Vec::new());
            }
        } else if !current.is_object() {
            *current = Value::Object(serde_json::Map::new());
        }
        let numeric = segment.parse::<usize>().ok();
        current = match (current, numeric) {
            (Value::Array(items), Some(index)) => {
                while items.len() <= index {
                    items.push(Value::Null);
                }
                &mut items[index]
            }
            (Value::Object(map), _) => map
                .entry(segment.clone())
                .or_insert_with(|| Value::Object(serde_json::Map::new())),
            // Unreachable: the normalization above made current a container.
            _ => return,
        };
    }
    match current {
        Value::Array(items) => {
            if let Ok(index) = last.parse::<usize>() {
                while items.len() <= index {
                    items.push(Value::Null);
                }
                items[index] = value;
            }
            // A non-numeric key into an array writes nothing; no path this
            // engine writes does that.
        }
        Value::Object(map) => {
            map.insert(last.clone(), value);
        }
        other => {
            *other = Value::Object(serde_json::Map::new());
            if let Value::Object(map) = other {
                map.insert(last.clone(), value);
            }
        }
    }
}

/// Remove `path` if it resolves — kopf's `dicts.remove`, tolerant of
/// mismatched containers (the diffbase storage catches `TypeError` the same
/// way: a non-walkable path removes nothing).
pub fn remove(container: &mut Value, path: &[String]) {
    let Some((last, parents)) = path.split_last() else {
        return;
    };
    let mut current = container;
    for segment in parents {
        let Some(next) = segment_mut(current, segment) else {
            return;
        };
        current = next;
    }
    match current {
        Value::Object(map) => {
            map.remove(last);
        }
        Value::Array(items) => {
            if let Ok(index) = last.parse::<usize>()
                && index < items.len()
            {
                items.remove(index);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn resolve_walks_objects_and_arrays() {
        let body = json!({
            "spec": {"containers": [{"image": "a"}, {"image": "b"}], "cancel": true},
        });
        assert_eq!(
            resolve(&body, &parse_field("spec.containers.1.image")),
            Some(&json!("b"))
        );
        assert_eq!(
            resolve(&body, &parse_field("spec.containers.5.image")),
            None
        );
        assert_eq!(resolve(&body, &parse_field("spec.cancel.x")), None);
        assert_eq!(resolve(&body, &parse_field("")), Some(&body));
    }

    #[test]
    fn ensure_creates_intermediate_objects() {
        let mut value = json!({});
        ensure(
            &mut value,
            &parse_field("metadata.annotations"),
            json!({"a": "b"}),
        );
        ensure(
            &mut value,
            &parse_field("metadata.labels.app"),
            json!("aiperf"),
        );
        assert_eq!(
            value,
            json!({"metadata": {"annotations": {"a": "b"}, "labels": {"app": "aiperf"}}})
        );
    }

    #[test]
    fn cherrypick_copies_only_present_fields() {
        let src = json!({"metadata": {"labels": {"a": "1"}, "name": "x"}, "spec": {}});
        let mut dst = json!({"spec": {}});
        cherrypick(
            &src,
            &mut dst,
            &[
                parse_field("metadata.labels"),
                parse_field("metadata.missing"),
            ],
        );
        assert_eq!(dst, json!({"spec": {}, "metadata": {"labels": {"a": "1"}}}));
    }

    #[test]
    fn remove_deletes_leaves_and_tolerates_mismatches() {
        let mut value = json!({"spec": {"inlineRecords": {"x": 1}, "other": 2}});
        remove(&mut value, &parse_field("spec.inlineRecords"));
        assert_eq!(value, json!({"spec": {"other": 2}}));
        remove(&mut value, &parse_field("spec.other.deep.path"));
        remove(&mut value, &parse_field("nope"));
        assert_eq!(value, json!({"spec": {"other": 2}}));
    }
}
