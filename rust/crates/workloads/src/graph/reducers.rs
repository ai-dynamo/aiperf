// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Channel reducers for `overwrite` and `add_messages` channels.
//!
//! [`ChanVal::Unset`] is the sentinel for a channel that has never been written
//! (distinct from a written JSON `null`).

use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::graph::model::ReducerName;
use bytes::Bytes;
use serde::{Serialize, Serializer};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

use crate::graph::encoded_message_forms::{EncodedMessageForm, EncodedMessageForms};

/// A channel value: either the never-written sentinel or a concrete JSON value.
#[derive(Debug, Clone)]
pub enum ChanVal {
    /// Never written.
    Unset,
    /// A concrete value; stored by clone, never mutated in place.
    Val(Value),
    /// A messages-array value plus the exact pre-serialized object for every
    /// entry. Reducers update both representations in lockstep so prompt splices
    /// clone wire slices instead of serializing channel values per successor.
    EncodedMessages {
        /// JSON array used for reducer IDs, snapshots, and public results.
        value: Value,
        /// Pre-serialized message objects aligned one-to-one with the array.
        wires: Vec<Bytes>,
        /// Separate normalization results; original wires remain the direct rendering.
        forms: Arc<EncodedMessageForms>,
    },
}

impl MemoryFootprintSource for ChanVal {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        match self {
            Self::Unset => {}
            Self::Val(value) => tracker.json("graph.channel.json", value),
            Self::EncodedMessages {
                value,
                wires,
                forms,
            } => {
                tracker.json("graph.channel.json", value);
                tracker.vector("graph.channel.wire_slots", wires);
                for wire in wires {
                    tracker.shared_bytes("graph.channel.wire_bytes", wire);
                }
                if tracker.enter_shared(forms) {
                    tracker.inline_value("graph.channel.forms_owner", forms.as_ref());
                    forms.record_memory(tracker);
                }
            }
        }
    }
}

impl PartialEq for ChanVal {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unset, Self::Unset) => true,
            (Self::Val(left), Self::Val(right)) => left == right,
            (
                Self::EncodedMessages { value: left, .. },
                Self::EncodedMessages { value: right, .. },
            )
            | (Self::EncodedMessages { value: left, .. }, Self::Val(right))
            | (Self::Val(left), Self::EncodedMessages { value: right, .. }) => left == right,
            _ => false,
        }
    }
}

impl Serialize for ChanVal {
    /// `Unset` serializes to the `{"$unset": true}` sentinel so a never-written
    /// channel round-trips distinctly from a written `null`; `Val` serializes
    /// verbatim.
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            ChanVal::Unset => serde_json::json!({ "$unset": true }).serialize(s),
            ChanVal::Val(v) => v.serialize(s),
            ChanVal::EncodedMessages { value, .. } => value.serialize(s),
        }
    }
}

impl ChanVal {
    /// The underlying `Value`, or `None` when unset.
    pub fn as_value(&self) -> Option<&Value> {
        match self {
            ChanVal::Unset => None,
            ChanVal::Val(v) => Some(v),
            ChanVal::EncodedMessages { value, .. } => Some(value),
        }
    }

    /// Construct an encoded messages channel from aligned decoded/wire pairs.
    pub fn encoded_messages(messages: Vec<(Value, Bytes)>) -> Self {
        let entries = messages
            .into_iter()
            .map(|(value, wire)| {
                let form = Arc::new(EncodedMessageForm::from_value(&value, &wire));
                (value, wire, form)
            })
            .collect();
        Self::from_message_entries(entries)
    }

    fn from_message_entries(messages: Vec<MessageEntry>) -> Self {
        let mut values = Vec::with_capacity(messages.len());
        let mut wires = Vec::with_capacity(messages.len());
        let mut entries = Vec::with_capacity(messages.len());
        for (value, wire, form) in messages {
            values.push(value);
            wires.push(wire);
            entries.push(form);
        }
        Self::EncodedMessages {
            value: Value::Array(values),
            wires,
            forms: Arc::new(EncodedMessageForms::from_entries(entries)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReducerError {
    /// Two or more nodes wrote an overwrite-typed channel concurrently.
    OverwriteConflict(String),
    /// `add_messages` received a non-list write value.
    NonListMessages { writer_id: String, got: String },
    /// An encoded channel's JSON array and wire-slice counts diverged.
    InvalidEncodedMessages { values: usize, wires: usize },
    /// Cached forms are not aligned with the original message wire identities.
    InvalidEncodedMessageForms,
    /// A reducer name is unknown.
    UnknownReducer(String),
}

impl std::fmt::Display for ReducerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReducerError::OverwriteConflict(ids) => write!(
                f,
                "overwrite-typed channel written by multiple nodes concurrently: {ids}"
            ),
            ReducerError::NonListMessages { writer_id, got } => write!(
                f,
                "add_messages reducer expected a list for writer '{writer_id}', got {got}"
            ),
            ReducerError::InvalidEncodedMessages { values, wires } => write!(
                f,
                "encoded messages value/wire count mismatch: {values} values, {wires} wires"
            ),
            ReducerError::InvalidEncodedMessageForms => {
                write!(f, "encoded messages wire/form identity mismatch")
            }
            ReducerError::UnknownReducer(name) => write!(f, "unknown reducer '{name}'"),
        }
    }
}

impl std::error::Error for ReducerError {}

/// One committed write: `(writer_node_id, value)`.
pub type Write = (String, ChanVal);

type MessageEntry = (Value, Bytes, Arc<EncodedMessageForm>);

/// Return the single writer's value; reject concurrent multi-writer.
pub fn overwrite_reducer(current: &ChanVal, writes: &[Write]) -> Result<ChanVal, ReducerError> {
    if writes.is_empty() {
        return Ok(current.clone());
    }
    if writes.len() > 1 {
        let ids = writes
            .iter()
            .map(|(id, _)| id.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(ReducerError::OverwriteConflict(ids));
    }
    Ok(writes[0].1.clone())
}

/// The JSON type name for a value, used in the non-array `add_messages` error.
fn value_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Extract a message's replacement key: `msg["id"]` when present and non-null.
fn message_id(msg: &Value) -> Option<&Value> {
    let obj = msg.as_object()?;
    match obj.get("id") {
        Some(Value::Null) | None => None,
        Some(id) => Some(id),
    }
}

/// Append writer values; replace prior messages whose `id` matches a new message.
///
/// Maintains an `id -> index` map keyed by the id `Value` itself, so every
/// lookup and update is O(1): a new message whose `id` matches an existing one
/// overwrites in place (last write to that id wins, keeping the original
/// position), otherwise it appends in encounter order. Building the result is
/// therefore O(n) in the total message count. `Value`'s `Hash` agrees with its
/// `Eq` (`-0.0` hashes as `0.0`, object members hash in sorted order), so the
/// ordering and replacement semantics are identical to a linear scan.
pub fn add_messages_reducer(current: &ChanVal, writes: &[Write]) -> Result<ChanVal, ReducerError> {
    let mut acc = message_pairs(current, None)?;
    // Id -> index over the accumulator (last write to an id wins).
    let mut id_index: HashMap<Value, usize> = HashMap::new();
    for (i, (msg, _, _)) in acc.iter().enumerate() {
        if let Some(id) = message_id(msg) {
            id_index.insert(id.clone(), i);
        }
    }
    for (writer_id, value) in writes {
        for (msg, wire, form) in message_pairs(value, Some(writer_id))? {
            if let Some(id) = message_id(&msg) {
                if let Some(&idx) = id_index.get(id) {
                    acc[idx] = (msg, wire, form);
                    continue;
                }
                id_index.insert(id.clone(), acc.len());
            }
            acc.push((msg, wire, form));
        }
    }
    Ok(ChanVal::from_message_entries(acc))
}

fn message_pairs(
    value: &ChanVal,
    writer_id: Option<&str>,
) -> Result<Vec<MessageEntry>, ReducerError> {
    match value {
        ChanVal::Unset => Ok(Vec::new()),
        ChanVal::Val(Value::Array(messages)) => messages
            .iter()
            .map(|message| {
                // `Value`'s `Display` is its compact JSON serialization.
                let wire = Bytes::from(message.to_string());
                let form = Arc::new(EncodedMessageForm::new(wire.clone()));
                Ok((message.clone(), wire, form))
            })
            .collect(),
        // Intentional asymmetry: a non-array *current* accumulator (writer_id
        // None) is treated as an empty base, so a channel that held a scalar
        // before its first add_messages write starts appending cleanly. A
        // *writer* (writer_id Some) supplying a non-array is a hard error,
        // because that is a malformed add_messages payload.
        ChanVal::Val(other) => match writer_id {
            None => Ok(Vec::new()),
            Some(writer_id) => Err(ReducerError::NonListMessages {
                writer_id: writer_id.to_string(),
                got: value_type_name(other).to_string(),
            }),
        },
        ChanVal::EncodedMessages {
            value,
            wires,
            forms,
        } => {
            let Value::Array(messages) = value else {
                return Err(ReducerError::NonListMessages {
                    writer_id: writer_id.unwrap_or("<current>").to_string(),
                    got: value_type_name(value).to_string(),
                });
            };
            if messages.len() != wires.len() {
                return Err(ReducerError::InvalidEncodedMessages {
                    values: messages.len(),
                    wires: wires.len(),
                });
            }
            if !forms.is_aligned(wires) {
                return Err(ReducerError::InvalidEncodedMessageForms);
            }
            Ok(messages
                .iter()
                .cloned()
                .zip(wires.iter().cloned())
                .zip(forms.entries().iter().cloned())
                .map(|((value, wire), form)| (value, wire, form))
                .collect())
        }
    }
}

/// Look up a reducer by name and apply it.
pub fn apply_reducer(
    name: ReducerName,
    current: &ChanVal,
    writes: &[Write],
) -> Result<ChanVal, ReducerError> {
    match name {
        ReducerName::Overwrite => overwrite_reducer(current, writes),
        ReducerName::AddMessages => add_messages_reducer(current, writes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn value(value: Value) -> ChanVal {
        ChanVal::Val(value)
    }

    /// Reduce `incoming` onto `current`, both lists of `{id, content}` messages.
    fn reduce(current: Value, incoming: Value) -> Vec<Value> {
        let out = add_messages_reducer(&value(current), &[("n0".into(), value(incoming))]).unwrap();
        out.as_value().unwrap().as_array().unwrap().clone()
    }

    #[test]
    fn add_messages_object_ids_replace_regardless_of_key_order() {
        let current = json!([{"id": {"a": 1, "b": 2}, "content": "old"}]);
        let incoming = json!([{"id": {"b": 2, "a": 1}, "content": "new"}]);
        assert_ne!(
            current[0]["id"].to_string(),
            incoming[0]["id"].to_string(),
            "the serializations must differ for this test to mean anything"
        );
        let out = reduce(current, incoming);
        assert_eq!(out.len(), 1, "an equal object id must replace, not append");
        assert_eq!(out[0]["content"], "new");
    }

    #[test]
    fn add_messages_nested_ids_replace_by_value_equality() {
        let current = json!([{"id": {"outer": [{"a": 1, "b": 2}], "c": 3}, "content": "old"}]);
        let incoming = json!([{"id": {"c": 3, "outer": [{"b": 2, "a": 1}]}, "content": "new"}]);
        let out = reduce(current, incoming);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["content"], "new");
    }

    #[test]
    fn add_messages_signed_zero_ids_replace() {
        // `Value` equality compares floats with `f64::eq`, so `-0.0` and `0.0`
        // are equal although they serialize differently.
        for (old, new) in [
            (json!(-0.0), json!(0.0)),
            (json!([-0.0]), json!([0.0])),
            (json!({"a": -0.0}), json!({"a": 0.0})),
        ] {
            assert_eq!(old, new);
            assert_ne!(old.to_string(), new.to_string());
            let out = reduce(
                json!([{"id": old, "content": "old"}]),
                json!([{"id": new, "content": "new"}]),
            );
            assert_eq!(out.len(), 1, "{old} and {new} must share one message");
            assert_eq!(out[0]["content"], "new");
        }
    }

    #[test]
    fn add_messages_distinct_ids_append() {
        // Distinct `Value`s must not merge: integer vs float, the same digits
        // as a string, unequal object members, and a `u64` above f64's exact
        // integer range against the nearest f64.
        for (first, second) in [
            (json!(0), json!(0.0)),
            (json!(1), json!(1.0)),
            (json!(1), json!("1")),
            (json!(0.0), json!("0.0")),
            (json!({"a": 1, "b": 2}), json!({"a": 1, "b": 3})),
            (
                json!(9_007_199_254_740_993u64),
                json!(9_007_199_254_740_992.0f64),
            ),
        ] {
            assert_ne!(first, second);
            let out = reduce(
                json!([{"id": first, "content": "first"}]),
                json!([{"id": second, "content": "second"}]),
            );
            assert_eq!(out.len(), 2, "{first} and {second} must stay distinct");
        }
    }

    #[test]
    fn overwrite_empty_returns_current() {
        assert_eq!(
            overwrite_reducer(&ChanVal::Val(json!("a")), &[]).unwrap(),
            ChanVal::Val(json!("a"))
        );
        assert_eq!(
            overwrite_reducer(&ChanVal::Unset, &[]).unwrap(),
            ChanVal::Unset
        );
    }

    #[test]
    fn overwrite_single_and_conflict() {
        assert_eq!(
            overwrite_reducer(&ChanVal::Unset, &[("n0".into(), value(json!("x")))]).unwrap(),
            ChanVal::Val(json!("x"))
        );
        let err = overwrite_reducer(
            &ChanVal::Unset,
            &[
                ("n0".into(), value(json!("x"))),
                ("n1".into(), value(json!("y"))),
            ],
        )
        .unwrap_err();
        assert_eq!(err, ReducerError::OverwriteConflict("n0, n1".into()));
    }

    #[test]
    fn add_messages_append() {
        let out = add_messages_reducer(
            &ChanVal::Unset,
            &[(
                "n0".into(),
                value(json!([{"role": "user", "content": "hi"}])),
            )],
        )
        .unwrap();
        assert_eq!(
            out,
            ChanVal::Val(json!([{"role": "user", "content": "hi"}]))
        );
    }

    #[test]
    fn add_messages_id_replace() {
        let current = ChanVal::Val(json!([{"id": "m1", "content": "old"}]));
        let out = add_messages_reducer(
            &current,
            &[(
                "n0".into(),
                value(json!([{"id": "m1", "content": "new"}, {"content": "plain"}])),
            )],
        )
        .unwrap();
        assert_eq!(
            out,
            ChanVal::Val(json!([{"id": "m1", "content": "new"}, {"content": "plain"}]))
        );
    }

    #[test]
    fn add_messages_repeated_ids_preserve_order() {
        // Existing accumulator carries ids "a" and "b" at positions 0 and 1.
        let current = ChanVal::Val(json!([{"id": "a", "v": 1}, {"id": "b", "v": 1}]));
        let out = add_messages_reducer(
            &current,
            &[
                (
                    "n0".into(),
                    value(json!([
                        {"id": "b", "v": 2},   // replace-in-place at index 1
                        {"id": "c", "v": 1},   // new id, appends at index 2
                        {"content": "plain"}   // no id, appends at index 3
                    ])),
                ),
                (
                    "n1".into(),
                    value(json!([
                        {"id": "a", "v": 3},   // replace-in-place at index 0
                        {"id": "c", "v": 2},   // replace-in-place at index 2
                        {"id": "d", "v": 1},   // new id, appends at index 4
                        {"id": "c", "v": 3}    // replace-in-place at index 2 again
                    ])),
                ),
            ],
        )
        .unwrap();
        // Explicitly encoded expected order: id-based replacements keep their
        // original position; new ids and id-less messages append in encounter
        // order; last write to a given id wins its slot.
        assert_eq!(
            out,
            ChanVal::Val(json!([
                {"id": "a", "v": 3},
                {"id": "b", "v": 2},
                {"id": "c", "v": 3},
                {"content": "plain"},
                {"id": "d", "v": 1}
            ]))
        );
    }

    fn encoded(wire: &'static [u8]) -> ChanVal {
        let wire = Bytes::from_static(wire);
        let value = serde_json::from_slice(&wire).unwrap();
        ChanVal::encoded_messages(vec![(value, wire)])
    }

    #[test]
    fn canonical_forms_follow_actual_wire_not_parallel_reducer_value() {
        let original = Bytes::from_static(br#"{ "role":"assistant", "content":"wire" }"#);
        let value = json!({"role":"user","content":"reducer"});
        let channel = ChanVal::encoded_messages(vec![(value.clone(), original.clone())]);
        let ChanVal::EncodedMessages { wires, forms, .. } = &channel else {
            panic!("encoded channel")
        };
        assert_eq!(wires, std::slice::from_ref(&original));
        assert_eq!(wires[0].as_ptr(), original.as_ptr());
        assert_eq!(channel.as_value(), Some(&json!([value])));
        let canonical = forms.canonical().unwrap();
        let emitted: Value = serde_json::from_slice(&original).unwrap();
        assert_eq!(
            canonical.wires()[0].as_ref(),
            serde_json::to_vec(&emitted).unwrap()
        );
        assert_eq!(canonical.first_role("assistant"), Some(0));
        assert_eq!(canonical.first_role("user"), None);
        assert_eq!(
            serde_json::to_value(&channel).unwrap(),
            channel.as_value().unwrap().clone()
        );
    }

    #[test]
    fn reductions_preserve_unchanged_forms_and_replace_matching_ids_in_place() {
        let initial = encoded(br#"{ "id":"a", "role":"user", "content":"old" }"#);
        let ChanVal::EncodedMessages {
            forms: initial_forms,
            ..
        } = &initial
        else {
            panic!("initial encoded channel")
        };
        let first_owner = initial_forms.entries()[0].clone();
        let mut current = initial.clone();
        for index in 0..8 {
            let message = json!({"id":format!("new-{index}"),"role":"assistant"});
            let wire = Bytes::from(serde_json::to_vec(&message).unwrap());
            current = add_messages_reducer(
                &current,
                &[(
                    "append".into(),
                    ChanVal::encoded_messages(vec![(message, wire)]),
                )],
            )
            .unwrap();
            let ChanVal::EncodedMessages { forms, .. } = &current else {
                panic!("reduced encoded channel")
            };
            assert!(Arc::ptr_eq(&forms.entries()[0], &first_owner));
        }
        let replacement = encoded(br#"{ "id":"a", "role":"system", "content":null }"#);
        let ChanVal::EncodedMessages {
            forms: replacement_forms,
            ..
        } = &replacement
        else {
            panic!("replacement encoded channel")
        };
        let expected_owner = replacement_forms.entries()[0].clone();
        let result = add_messages_reducer(&current, &[("replace".into(), replacement)]).unwrap();
        let ChanVal::EncodedMessages { wires, forms, .. } = &result else {
            panic!("result encoded channel")
        };
        assert_eq!(wires.len(), 9);
        assert!(Arc::ptr_eq(&forms.entries()[0], &expected_owner));
        assert_eq!(forms.canonical().unwrap().first_role("system"), Some(0));
        assert_eq!(forms.canonical().unwrap().first_role("user"), None);
        assert_eq!(
            initial_forms.canonical().unwrap().first_role("user"),
            Some(0)
        );
    }

    #[test]
    fn overwrite_and_no_write_clones_share_forms_and_defer_wire_errors() {
        let invalid = Bytes::from_static(br#"{broken}"#);
        let current = ChanVal::encoded_messages(vec![(json!({"id":"bad"}), invalid.clone())]);
        let ChanVal::EncodedMessages {
            forms: original, ..
        } = &current
        else {
            panic!("encoded channel")
        };
        assert!(original.canonical().is_err());
        for result in [
            overwrite_reducer(&current, &[]).unwrap(),
            overwrite_reducer(&ChanVal::Unset, &[("write".into(), current.clone())]).unwrap(),
            add_messages_reducer(&current, &[]).unwrap(),
        ] {
            let ChanVal::EncodedMessages { wires, forms, .. } = result else {
                panic!("retained encoded channel")
            };
            assert_eq!(wires, std::slice::from_ref(&invalid));
            assert!(forms.canonical().is_err());
            assert!(Arc::ptr_eq(&forms.entries()[0], &original.entries()[0]));
        }
        let cloned = current.clone();
        let ChanVal::EncodedMessages { forms, .. } = cloned else {
            panic!("cloned channel")
        };
        assert!(Arc::ptr_eq(&forms, original));
    }

    #[test]
    fn inventory_deduplicates_shared_forms_and_canonical_backing() {
        for is_canonical in [false, true] {
            let message = json!({"role":"assistant","content":"reply"});
            let canonical_wire = serde_json::to_vec(&message).unwrap();
            let wire = if is_canonical {
                Bytes::from(canonical_wire.clone())
            } else {
                Bytes::from_static(br#"{ "role":"assistant", "content":"reply" }"#)
            };
            let channel = ChanVal::encoded_messages(vec![(message, wire)]);
            let cloned = channel.clone();
            let mut tracker = MemoryTracker::default();
            channel.record_memory(&mut tracker);
            cloned.record_memory(&mut tracker);
            let report = tracker.finish();
            let component = |name| {
                report
                    .components
                    .iter()
                    .find(|row| row.name == name)
                    .unwrap()
            };
            assert_eq!(component("graph.channel.forms_owner").elements, 1);
            assert_eq!(component("graph.channel.message_form_owner").elements, 1);
            assert_eq!(
                component("graph.channel.canonical_bytes").accounted_bytes,
                if is_canonical {
                    0
                } else {
                    canonical_wire.len() as u64
                }
            );
            assert!(report.untracked_owners.is_empty());
        }
    }

    #[test]
    fn reducers_reject_forms_for_a_different_original_wire() {
        let mut channel = encoded(br#"{"role":"user","content":"old"}"#);
        let ChanVal::EncodedMessages { wires, .. } = &mut channel else {
            panic!("encoded channel")
        };
        wires[0] = Bytes::from_static(br#"{"role":"user","content":"new"}"#);
        assert_eq!(
            add_messages_reducer(&channel, &[]).unwrap_err(),
            ReducerError::InvalidEncodedMessageForms
        );
    }

    #[test]
    fn add_messages_non_list_errors() {
        let err = add_messages_reducer(&ChanVal::Unset, &[("n0".into(), value(json!("bad")))])
            .unwrap_err();
        assert_eq!(
            err,
            ReducerError::NonListMessages {
                writer_id: "n0".into(),
                got: "string".into()
            }
        );
    }
}
