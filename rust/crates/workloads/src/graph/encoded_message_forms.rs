// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Separate cached Value-normalized forms of immutable graph channel wires.
//!
//! These forms do not replace the original wires or the reducer's decoded
//! values. Only a normalization variant may select them for emission.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use bytes::{Bytes, BytesMut};
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;
use std::ops::Range;

/// A cached normalization failure; publication of the original wire still succeeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalMessageError {
    message: String,
}

impl fmt::Display for CanonicalMessageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for CanonicalMessageError {}

impl From<serde_json::Error> for CanonicalMessageError {
    fn from(error: serde_json::Error) -> Self {
        Self {
            message: error.to_string(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct EncodedMessageForm {
    original: Bytes,
    canonical: Result<CanonicalMessage, CanonicalMessageError>,
}

#[derive(Debug)]
struct CanonicalMessage {
    wire: Bytes,
    role: Option<String>,
    marker_edit: MarkerEdit,
}

#[derive(Debug, Clone)]
enum MarkerEdit {
    None,
    Text(Range<usize>),
    Parts {
        insert: usize,
        has_parts: bool,
        first_text: Option<Range<usize>>,
    },
}

#[derive(Deserialize)]
struct ContentField<'a> {
    #[serde(borrow)]
    content: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct TextField<'a> {
    #[serde(borrow)]
    text: Option<&'a RawValue>,
}

impl CanonicalMessage {
    fn from_value(value: &Value, original: Option<&Bytes>) -> Result<Self, CanonicalMessageError> {
        let encoded = serde_json::to_vec(value)?;
        let wire = match original.filter(|original| original.as_ref() == encoded.as_slice()) {
            Some(original) => original.clone(),
            None => Bytes::from(encoded),
        };
        let marker_edit = MarkerEdit::compile(value, &wire)?;
        Ok(Self {
            wire,
            role: value.get("role").and_then(Value::as_str).map(str::to_owned),
            marker_edit,
        })
    }

    /// Normalize a decoded value whose wire the caller already holds.
    ///
    /// `Ok(None)` reports a pair that is not byte-aligned — the value does not
    /// reproduce the wire — so the caller keeps the wire as the normalization
    /// source instead of trusting the decoded value.
    fn from_aligned_value(
        value: &Value,
        wire: &Bytes,
    ) -> Result<Option<Self>, CanonicalMessageError> {
        if serde_json::to_vec(value)?.as_slice() != wire.as_ref() {
            return Ok(None);
        }
        Ok(Some(Self {
            wire: wire.clone(),
            role: value.get("role").and_then(Value::as_str).map(str::to_owned),
            marker_edit: MarkerEdit::compile(value, wire)?,
        }))
    }
}

impl MarkerEdit {
    fn compile(value: &Value, wire: &[u8]) -> Result<Self, CanonicalMessageError> {
        let Some(content @ (Value::String(_) | Value::Array(_))) = value.get("content") else {
            return Ok(Self::None);
        };
        let fields: ContentField<'_> = serde_json::from_slice(wire)?;
        let Some(raw) = fields.content else {
            return Ok(Self::None);
        };
        let start = raw.get().as_ptr() as usize - wire.as_ptr() as usize;
        match content {
            Value::String(_) => Ok(Self::Text(start + 1..start + raw.get().len() - 1)),
            Value::Array(parts) => {
                let first_text = if parts.first().is_some_and(|part| {
                    part.as_object().is_some_and(|object| object.len() == 2)
                        && part.get("type").and_then(Value::as_str) == Some("text")
                        && part.get("text").is_some_and(Value::is_string)
                }) {
                    let raw_parts: Vec<&RawValue> = serde_json::from_str(raw.get())?;
                    let first: TextField<'_> = serde_json::from_str(raw_parts[0].get())?;
                    first.text.map(|text| {
                        let start = text.get().as_ptr() as usize - wire.as_ptr() as usize;
                        start..start + text.get().len()
                    })
                } else {
                    None
                };
                Ok(Self::Parts {
                    insert: start + 1,
                    has_parts: !parts.is_empty(),
                    first_text,
                })
            }
            _ => Ok(Self::None),
        }
    }

    fn apply(&self, wire: &Bytes, marker: &str) -> Result<Bytes, CanonicalMessageError> {
        let (insert, prefix, comma) = match self {
            Self::None => return Ok(wire.clone()),
            Self::Text(interior) => {
                let encoded = serde_json::to_vec(marker)?;
                let prefix = &encoded[1..encoded.len() - 1];
                if wire[interior.clone()].starts_with(prefix) {
                    return Ok(wire.clone());
                }
                (interior.start, prefix.to_vec(), false)
            }
            Self::Parts {
                insert,
                has_parts,
                first_text,
            } => {
                let text = marker.trim_end();
                let encoded = serde_json::to_vec(text)?;
                if first_text
                    .as_ref()
                    .is_some_and(|range| wire[range.clone()] == encoded)
                {
                    return Ok(wire.clone());
                }
                (
                    *insert,
                    serde_json::to_vec(&serde_json::json!({"type":"text","text":text}))?,
                    *has_parts,
                )
            }
        };
        let mut marked = BytesMut::with_capacity(wire.len() + prefix.len() + usize::from(comma));
        marked.extend_from_slice(&wire[..insert]);
        marked.extend_from_slice(&prefix);
        if comma {
            marked.extend_from_slice(b",");
        }
        marked.extend_from_slice(&wire[insert..]);
        Ok(marked.freeze())
    }
}

impl EncodedMessageForm {
    pub(crate) fn new(original: Bytes) -> Self {
        let canonical: Result<CanonicalMessage, CanonicalMessageError> = (|| {
            let value: Value = serde_json::from_slice(&original)?;
            CanonicalMessage::from_value(&value, Some(&original))
        })();
        Self {
            original,
            canonical,
        }
    }

    /// Build from the decoded value the caller already holds beside its wire.
    ///
    /// An aligned pair (the value reproduces the wire byte-for-byte) is
    /// normalized from the decoded value, so the wire is never re-parsed and
    /// the result is identical to [`Self::new`]. Any other pair — a fragment
    /// slot, a placeholder decoded value, or a non-canonical spelling — falls
    /// back to the wire, which stays the normalization authority.
    pub(crate) fn from_value(value: &Value, original: &Bytes) -> Self {
        match CanonicalMessage::from_aligned_value(value, original) {
            Ok(Some(aligned)) => Self {
                original: original.clone(),
                canonical: Ok(aligned),
            },
            // Not an aligned pair, or the value could not be re-encoded: the
            // wire is the normalization authority, exactly as in `new`.
            _ => Self::new(original.clone()),
        }
    }
}

/// Immutable normalized wire slices and first-role positions for one channel value.
#[derive(Debug)]
pub struct CanonicalMessages {
    wires: Vec<Bytes>,
    first_roles: HashMap<String, usize>,
    marker_edits: Vec<MarkerEdit>,
}

impl CanonicalMessages {
    /// Borrow cached normalized slices without building a per-request wire list.
    pub fn wires(&self) -> &[Bytes] {
        &self.wires
    }

    /// Find the first role match, including messages without markable content.
    pub fn first_role(&self, role: &str) -> Option<usize> {
        self.first_roles.get(role).copied()
    }

    pub(crate) fn marked_wires(
        &self,
        marker: &str,
        role: &str,
    ) -> Result<Vec<Bytes>, CanonicalMessageError> {
        let mut wires = self.wires.clone();
        if let Some(index) = self.first_role(role) {
            wires[index] = self.marker_edits[index].apply(&wires[index], marker)?;
        }
        Ok(wires)
    }

    pub(crate) fn from_framed_array(bytes: &[u8]) -> Result<Self, CanonicalMessageError> {
        let values: Vec<Value> = serde_json::from_slice(bytes)?;
        let messages = values
            .iter()
            .map(|value| CanonicalMessage::from_value(value, None))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::from_messages(&messages))
    }

    fn from_messages<'a>(messages: impl IntoIterator<Item = &'a CanonicalMessage>) -> Self {
        let messages = messages.into_iter();
        let (lower, upper) = messages.size_hint();
        let capacity = upper.unwrap_or(lower);
        let mut wires = Vec::with_capacity(capacity);
        let mut marker_edits = Vec::with_capacity(capacity);
        let mut first_roles = HashMap::new();
        for (index, message) in messages.enumerate() {
            wires.push(message.wire.clone());
            marker_edits.push(message.marker_edit.clone());
            if let Some(role) = &message.role {
                first_roles.entry(role.clone()).or_insert(index);
            }
        }
        Self {
            wires,
            first_roles,
            marker_edits,
        }
    }
}

/// Shared per-message normalization results plus one immutable channel projection.
/// Reducers retain unchanged message owners when publishing a successor value.
#[derive(Debug)]
pub struct EncodedMessageForms {
    entries: Vec<Arc<EncodedMessageForm>>,
    canonical: Result<CanonicalMessages, CanonicalMessageError>,
}

impl EncodedMessageForms {
    pub(crate) fn from_entries(entries: Vec<Arc<EncodedMessageForm>>) -> Self {
        let canonical = if entries.iter().all(|entry| entry.canonical.is_ok()) {
            Ok(CanonicalMessages::from_messages(
                entries
                    .iter()
                    .filter_map(|entry| entry.canonical.as_ref().ok()),
            ))
        } else {
            // Custom publications inject comma-delimited fragments,
            // not necessarily one value per slot. Normalize their exact framed
            // array here, while leaving original wire slots untouched. Positions
            // in the projection refer to decoded messages, not fragment slots.
            let mut framed = BytesMut::new();
            framed.extend_from_slice(b"[");
            for (index, entry) in entries.iter().enumerate() {
                if index != 0 {
                    framed.extend_from_slice(b",");
                }
                framed.extend_from_slice(&entry.original);
            }
            framed.extend_from_slice(b"]");
            CanonicalMessages::from_framed_array(&framed)
        };
        Self { entries, canonical }
    }

    /// Read a cached form or its deferred error; neither case reparses the wire.
    pub fn canonical(&self) -> Result<&CanonicalMessages, &CanonicalMessageError> {
        self.canonical.as_ref()
    }

    pub(crate) fn entries(&self) -> &[Arc<EncodedMessageForm>] {
        &self.entries
    }

    pub(crate) fn is_aligned(&self, wires: &[Bytes]) -> bool {
        self.entries.len() == wires.len()
            && self.entries.iter().zip(wires).all(|(entry, wire)| {
                entry.original.len() == wire.len() && entry.original.as_ptr() == wire.as_ptr()
            })
    }
}

impl MemoryFootprintSource for EncodedMessageForms {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.vector("graph.channel.form_slots", &self.entries);
        for entry in &self.entries {
            if !tracker.enter_shared(entry) {
                continue;
            }
            tracker.inline_value("graph.channel.message_form_owner", entry.as_ref());
            tracker.shared_bytes("graph.channel.form_original_bytes", &entry.original);
            match &entry.canonical {
                Ok(message) => {
                    tracker.shared_bytes("graph.channel.canonical_bytes", &message.wire);
                    if let Some(role) = &message.role {
                        tracker.string("graph.channel.message_form_role", role);
                    }
                }
                Err(error) => tracker.string("graph.channel.canonical_error", &error.message),
            }
        }
        match &self.canonical {
            Ok(canonical) => canonical.record_memory(tracker),
            Err(error) => tracker.string("graph.channel.canonical_error", &error.message),
        }
    }
}

impl MemoryFootprintSource for CanonicalMessages {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.vector("graph.channel.canonical_slots", &self.wires);
        tracker.vector("graph.channel.marker_edits", &self.marker_edits);
        for wire in &self.wires {
            tracker.shared_bytes("graph.channel.canonical_bytes", wire);
        }
        tracker.hash_map("graph.channel.first_roles", &self.first_roles);
        for role in self.first_roles.keys() {
            tracker.string("graph.channel.first_role_keys", role);
        }
    }
}

impl MemoryFootprintSource for CanonicalMessageError {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.string("graph.channel.canonical_error", &self.message);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forms(wires: &[Bytes]) -> EncodedMessageForms {
        EncodedMessageForms::from_entries(
            wires
                .iter()
                .map(|wire| Arc::new(EncodedMessageForm::new(wire.clone())))
                .collect(),
        )
    }

    /// The observable normalization of one form: canonical wire bytes, role,
    /// and the marked wire produced by the compiled marker edit.
    fn normalized(form: &EncodedMessageForm) -> Result<(Bytes, Option<String>, Bytes), String> {
        match &form.canonical {
            Ok(message) => Ok((
                message.wire.clone(),
                message.role.clone(),
                message
                    .marker_edit
                    .apply(&message.wire, "marker\n")
                    .map_err(|error| error.to_string())?,
            )),
            Err(error) => Err(error.to_string()),
        }
    }

    #[test]
    fn decoded_value_construction_is_byte_identical_to_wire_parsing() {
        for raw in [
            br#"{"role":"user","content":[{"type":"text","text":"hello"}]}"#.as_slice(),
            br#"{"role":"user","content":"marker\ntext","extra":{"b":1,"a":2}}"#.as_slice(),
            br#"{"role":"assistant"}"#.as_slice(),
            br#"{"role":"user","content":null}"#.as_slice(),
            br#"{"role":"user","content":42}"#.as_slice(),
            br#"{"role":"user","content":[]}"#.as_slice(),
            br#"{"role":"tool","content":[{"type":"text","text":"body"}],"id":"x"}"#.as_slice(),
            b"null".as_slice(),
            b"42".as_slice(),
            b"[]".as_slice(),
        ] {
            let wire = Bytes::from_static(raw);
            let value: Value = serde_json::from_slice(&wire).unwrap();
            // The aligned pair takes the fast path: the decoded value
            // reproduces the wire, so the wire is never re-parsed.
            assert!(
                CanonicalMessage::from_aligned_value(&value, &wire)
                    .unwrap()
                    .is_some(),
                "wire {raw:?} must be aligned"
            );
            let parsed = EncodedMessageForm::new(wire.clone());
            let decoded = EncodedMessageForm::from_value(&value, &wire);
            assert_eq!(decoded.original, parsed.original);
            assert_eq!(normalized(&decoded), normalized(&parsed), "wire {raw:?}");
        }
    }

    #[test]
    fn unaligned_pairs_keep_the_wire_as_the_normalization_authority() {
        for (value, raw) in [
            (Value::Null, br#"{"role":"user","content":["x""#.as_slice()),
            (Value::Null, b"broken".as_slice()),
            (
                serde_json::json!({"role":"user"}),
                br#"{"role":"assistant"}"#.as_slice(),
            ),
        ] {
            let wire = Bytes::from_static(raw);
            assert!(
                CanonicalMessage::from_aligned_value(&value, &wire)
                    .unwrap()
                    .is_none(),
                "wire {raw:?} must not be aligned"
            );
            let parsed = EncodedMessageForm::new(wire.clone());
            let decoded = EncodedMessageForm::from_value(&value, &wire);
            assert_eq!(decoded.original, parsed.original);
            assert_eq!(normalized(&decoded), normalized(&parsed), "wire {raw:?}");
        }
        // A non-canonical spelling is the same message but not the same bytes,
        // so it also keeps the wire as the normalization source.
        for raw in [
            br#"{ "role":"user", "content":"a" }"#.as_slice(),
            br#"{ "z":1e0, "role":"assistant", "content":"a", "nested":[1, { "k":true }] }"#
                .as_slice(),
        ] {
            let wire = Bytes::from_static(raw);
            let value: Value = serde_json::from_slice(&wire).unwrap();
            assert!(
                CanonicalMessage::from_aligned_value(&value, &wire)
                    .unwrap()
                    .is_none(),
                "wire {raw:?} must not be aligned"
            );
            assert_eq!(
                normalized(&EncodedMessageForm::from_value(&value, &wire)),
                normalized(&EncodedMessageForm::new(wire)),
                "wire {raw:?}"
            );
        }
    }

    #[test]
    fn channel_projection_from_decoded_values_matches_wire_derived_projection() {
        let wires = vec![
            Bytes::from_static(
                br#"{ "z":1e0, "role":"assistant", "content":"a", "nested":[1, { "k":true }] }"#,
            ),
            Bytes::from_static(br#"{"role":"user","content":[{"type":"text","text":"hello"}]}"#),
            Bytes::from_static(br#"{"role":"user","content":"later"}"#),
        ];
        let from_wire = forms(&wires);
        let from_value = EncodedMessageForms::from_entries(
            wires
                .iter()
                .map(|wire| {
                    let value: Value = serde_json::from_slice(wire).unwrap();
                    Arc::new(EncodedMessageForm::from_value(&value, wire))
                })
                .collect(),
        );
        assert!(from_value.is_aligned(&wires));
        let expected = from_wire.canonical().unwrap();
        let actual = from_value.canonical().unwrap();
        assert_eq!(actual.wires(), expected.wires());
        assert_eq!(actual.first_role("user"), expected.first_role("user"));
        assert_eq!(
            actual.marked_wires("marker\n", "user").unwrap(),
            expected.marked_wires("marker\n", "user").unwrap()
        );
    }

    #[test]
    fn canonical_forms_match_the_wire_value_round_trip_without_replacing_originals() {
        let wires = vec![
            Bytes::from_static(
                br#"{ "z":1e0, "role":"assistant", "content":"a", "nested":[1, { "k":true }] }"#,
            ),
            Bytes::from_static(br#"{"role":"user","content":[{"type":"text","text":"hello"}]}"#),
        ];
        let before = wires.clone();
        let forms = forms(&wires);
        for (original, canonical) in wires.iter().zip(forms.canonical().unwrap().wires()) {
            let value: Value = serde_json::from_slice(original).unwrap();
            assert_eq!(canonical.as_ref(), serde_json::to_vec(&value).unwrap());
        }
        assert_eq!(wires, before);
        assert_ne!(&wires[0], &forms.canonical().unwrap().wires()[0]);
    }

    #[test]
    fn already_canonical_bytes_and_repeated_access_share_the_same_backing() {
        let wire = Bytes::from(serde_json::to_vec(&serde_json::json!({"role":"user"})).unwrap());
        let forms = forms(std::slice::from_ref(&wire));
        let canonical = forms.canonical().unwrap();
        assert_eq!(canonical.wires()[0].as_ptr(), wire.as_ptr());
        assert!(std::ptr::eq(canonical, forms.canonical().unwrap()));
        assert_eq!(
            canonical.wires().as_ptr(),
            forms.canonical().unwrap().wires().as_ptr()
        );
    }

    #[test]
    fn first_role_selection_does_not_skip_missing_or_unmarkable_content() {
        for first in [
            serde_json::json!({"role":"user"}),
            serde_json::json!({"role":"user","content":null}),
            serde_json::json!({"role":"user","content":42}),
            serde_json::json!({"role":"user","content":"[marker]\nhello"}),
            serde_json::json!({"role":"user","content":[{"type":"text","text":"[marker]"}]}),
        ] {
            let wires = [first, serde_json::json!({"role":"user","content":"later"})]
                .iter()
                .map(|value| Bytes::from(serde_json::to_vec(value).unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(
                forms(&wires).canonical().unwrap().first_role("user"),
                Some(0)
            );
        }
        let wires = [
            Bytes::from_static(br#"{"role":"assistant"}"#),
            Bytes::from_static(br#"{"role":"system","content":null}"#),
            Bytes::from_static(br#"{"role":"system","content":"later"}"#),
        ];
        let forms = forms(&wires);
        assert_eq!(forms.canonical().unwrap().first_role("system"), Some(1));
        assert_eq!(forms.canonical().unwrap().first_role("user"), None);
        assert!(forms.canonical().unwrap().wires().len() == 3);
        assert!(self::forms(&[]).canonical().unwrap().wires().is_empty());
    }

    #[test]
    fn fragment_projection_preserves_framed_array_positions_and_original_slots() {
        for wires in [
            vec![Bytes::from_static(
                br#"null,{"role":"user","content":null},{"role":"user","content":"later"}"#,
            )],
            vec![
                Bytes::from_static(br#"{"role":"assistant"},42"#),
                Bytes::from_static(br#"{"role":"user","content":"later"}"#),
            ],
            vec![
                Bytes::from_static(br#"{"role":"user","content":["first""#),
                Bytes::from_static(br#""second"]}"#),
            ],
            vec![Bytes::from_static(b"")],
        ] {
            let forms = forms(&wires);
            let canonical = forms.canonical().unwrap();
            let framed = format!(
                "[{}]",
                wires
                    .iter()
                    .map(|wire| std::str::from_utf8(wire).unwrap())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            let expected: Vec<Value> = serde_json::from_str(&framed).unwrap();
            assert_eq!(canonical.wires().len(), expected.len());
            assert_eq!(
                canonical.first_role("user"),
                expected
                    .iter()
                    .position(|value| value.get("role").and_then(Value::as_str) == Some("user"))
            );
            for (wire, expected) in canonical.wires().iter().zip(&expected) {
                assert_eq!(wire.as_ref(), serde_json::to_vec(expected).unwrap());
            }
            assert!(forms.is_aligned(&wires));
        }
    }

    #[test]
    fn compiled_marker_edits_match_value_reference_without_retaining_trees() {
        for content in [
            Value::Null,
            serde_json::json!(17),
            serde_json::json!("text\\\"\n\\tail"),
            serde_json::json!("marker\ntext"),
            serde_json::json!([]),
            serde_json::json!([{"type":"text","text":"body"}]),
            serde_json::json!([{"text":"marker","type":"text"}]),
            serde_json::json!([{"type":"text","text":"marker","extra":true}]),
        ] {
            for marker in ["marker\n", "quoted \\\"\n", "", "unicodé\t"] {
                let first = serde_json::json!({"role":"user","content":content});
                let wires = [Bytes::from(serde_json::to_vec(&first).unwrap())];
                let forms = forms(&wires);
                let mut expected = first;
                match expected.get_mut("content") {
                    Some(Value::String(text)) if !text.starts_with(marker) => {
                        text.insert_str(0, marker)
                    }
                    Some(Value::Array(parts)) => {
                        let part = serde_json::json!({"type":"text","text":marker.trim_end()});
                        if parts.first() != Some(&part) {
                            parts.insert(0, part);
                        }
                    }
                    _ => {}
                }
                assert_eq!(
                    forms
                        .canonical()
                        .unwrap()
                        .marked_wires(marker, "user")
                        .unwrap()[0]
                        .as_ref(),
                    serde_json::to_vec(&expected).unwrap()
                );
            }
        }
    }

    #[test]
    fn invalid_wire_is_a_cached_error_not_a_publication_failure() {
        let wire = Bytes::from_static(br#"{ "role": "assistant", broken }"#);
        let forms = forms(std::slice::from_ref(&wire));
        let first = forms.canonical().unwrap_err();
        assert!(std::ptr::eq(first, forms.canonical().unwrap_err()));
        assert_eq!(forms.entries[0].original, wire);
        assert!(forms.is_aligned(&[wire]));
    }
}
