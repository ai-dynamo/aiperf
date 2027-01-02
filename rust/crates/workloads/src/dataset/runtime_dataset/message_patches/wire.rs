// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prove source-to-wire positions and prepare bounded scalar holes once.

use std::cell::Cell;
use std::collections::HashMap;
use std::io::{self, Write};
use std::ops::Range;

use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::segment_store::program::{ByteView, Hole, PromptItem};
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};
use bytes::Bytes;
use serde::ser::{Error as _, SerializeMap, SerializeSeq};
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::program_bindings::{MessageTextPatch, SessionTextValue, TextEdge};

const TEXT_PART_PREFIX: &[u8] = br#"{"type":"text","text":""#;
const TEXT_PART_SUFFIX: &[u8] = br#""}"#;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CarrierKey {
    wire: ByteView,
    edge: TextEdge,
    before: Option<Handle>,
    after: Option<Handle>,
    value: Option<SessionTextValue>,
}

/// Own-fragment correspondence established by the endpoint binding pass.
pub(crate) struct CarrierSource<'a> {
    pub(crate) messages: &'a [Value],
    pub(crate) wires: &'a [Bytes],
    pub(crate) views: &'a [ByteView],
    pub(crate) target: usize,
}

/// Preparation-local caches; no runtime values or complete histories are retained.
#[derive(Default)]
pub(crate) struct Compiler {
    literals: HashMap<Handle, String>,
    carriers: HashMap<CarrierKey, PromptItem>,
}

impl Compiler {
    pub(crate) fn prepare(
        &mut self,
        patch: MessageTextPatch,
        source: CarrierSource<'_>,
        store: &mut LayeredSegmentBuilder,
    ) -> Result<PromptItem> {
        if let Some(value) = patch.value {
            value.validate_policy()?;
        }
        if source.messages.len() != source.wires.len() || source.views.len() != source.wires.len() {
            return Err(invalid(
                "message patch requires one-to-one source-to-wire correspondence",
            ));
        }
        let mut target_span = None;
        for (index, (message, wire)) in source.messages.iter().zip(source.wires).enumerate() {
            if index == source.target {
                target_span = Some(content_span(message, wire)?);
            } else {
                verify(message, wire)?;
            }
        }
        let span =
            target_span.ok_or_else(|| invalid("message patch target has no endpoint wire"))?;
        let wire = source
            .wires
            .get(source.target)
            .ok_or_else(|| invalid("message patch wire is missing"))?;
        let key = CarrierKey {
            wire: *source
                .views
                .get(source.target)
                .ok_or_else(|| invalid("message patch view is missing"))?,
            edge: patch.edge,
            before: patch.before,
            after: patch.after,
            value: patch.value,
        };
        if let Some(item) = self.carriers.get(&key) {
            return Ok(item.clone());
        }
        let mut before = self.literal(patch.before, store)?;
        let mut after = self.literal(patch.after, store)?;
        let width = patch.value.map_or(0, |value| usize::from(value.width));
        let parts = source.messages[source.target]
            .get("content")
            .and_then(Value::as_array);
        if parts.is_some() {
            // The recorded array receives a separate text part. Only marker
            // layout whitespace is trimmed; authored parts are never rewritten.
            if width == 0 {
                before.push_str(&after);
                before = before
                    .trim_matches(|character: char| character.is_ascii_whitespace())
                    .to_owned();
                after.clear();
            } else {
                before = before
                    .trim_start_matches(|character: char| character.is_ascii_whitespace())
                    .to_owned();
                after = after
                    .trim_end_matches(|character: char| character.is_ascii_whitespace())
                    .to_owned();
            }
        }
        let before = encoded_text(&before)?;
        let after = encoded_text(&after)?;
        let insertion = match patch.edge {
            TextEdge::Prefix => span.start,
            TextEdge::Suffix => span.end,
        };
        let capacity = wire
            .len()
            .checked_add(before.len())
            .and_then(|size| size.checked_add(width))
            .and_then(|size| size.checked_add(after.len()))
            .and_then(|size| {
                size.checked_add(if parts.is_some() {
                    TEXT_PART_PREFIX.len() + TEXT_PART_SUFFIX.len() + 1
                } else {
                    0
                })
            })
            .ok_or_else(|| invalid("prepared message patch size overflow"))?;
        let mut prepared = Vec::with_capacity(capacity);
        prepared.extend_from_slice(&wire[..insertion]);
        if let Some(parts) = parts {
            if patch.edge == TextEdge::Suffix && !parts.is_empty() {
                prepared.push(b',');
            }
            prepared.extend_from_slice(TEXT_PART_PREFIX);
        }
        prepared.extend_from_slice(&before);
        let start = prepared.len();
        prepared.resize(
            start
                .checked_add(width)
                .ok_or_else(|| invalid("message hole size overflow"))?,
            b'0',
        );
        let end = prepared.len();
        prepared.extend_from_slice(&after);
        if let Some(parts) = parts {
            prepared.extend_from_slice(TEXT_PART_SUFFIX);
            if patch.edge == TextEdge::Prefix && !parts.is_empty() {
                prepared.push(b',');
            }
        }
        prepared.extend_from_slice(&wire[insertion..]);
        let handle = store.intern_raw(prepared)?;
        let view = ByteView::new(store, handle)?;
        let item = if let Some(value) = patch.value {
            PromptItem::Patched {
                wire: view,
                holes: vec![Hole {
                    range: u32::try_from(start)
                        .map_err(|_| invalid("message hole start exceeds u32"))?
                        ..u32::try_from(end)
                            .map_err(|_| invalid("message hole end exceeds u32"))?,
                    // Session scalar keys resolve to one immutable byte value.
                    value: 0,
                }]
                .into_boxed_slice(),
                from: value.key,
            }
        } else {
            PromptItem::Seg(view)
        };
        self.carriers.insert(key, item.clone());
        Ok(item)
    }

    fn literal(&mut self, handle: Option<Handle>, store: &dyn SegmentStore) -> Result<String> {
        let Some(handle) = handle else {
            return Ok(String::new());
        };
        if let Some(text) = self.literals.get(&handle) {
            return Ok(text.clone());
        }
        let text: String = serde_json::from_slice(store.bytes(store.view(handle)?)?)?;
        self.literals.insert(handle, text.clone());
        Ok(text)
    }
}

fn encoded_text(text: &str) -> Result<Bytes> {
    let json = Bytes::from(serde_json::to_vec(text)?);
    Ok(json.slice(1..json.len() - 1))
}

struct Verifier<'a> {
    wire: &'a [u8],
    position: &'a Cell<usize>,
}

impl Write for Verifier<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let start = self.position.get();
        let end = start
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::other("message wire length overflow"))?;
        if self.wire.get(start..end) != Some(bytes) {
            return Err(io::Error::other(
                "endpoint changed recorded source message layout",
            ));
        }
        self.position.set(end);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn verify(message: &Value, wire: &[u8]) -> Result<()> {
    let position = Cell::new(0);
    serde_json::to_writer(
        Verifier {
            wire,
            position: &position,
        },
        message,
    )?;
    if position.get() != wire.len() {
        return Err(invalid(
            "endpoint appended bytes to recorded source message",
        ));
    }
    Ok(())
}

struct LocatedMessage<'a> {
    message: &'a Map<String, Value>,
    position: &'a Cell<usize>,
    span: &'a Cell<Option<(usize, usize)>>,
}

impl Serialize for LocatedMessage<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.message.len()))?;
        for (name, value) in self.message {
            if name == "content" {
                match value {
                    Value::String(text) => map.serialize_entry(
                        name,
                        &LocatedText {
                            text,
                            position: self.position,
                            span: self.span,
                        },
                    )?,
                    Value::Array(parts) => map.serialize_entry(
                        name,
                        &LocatedParts {
                            parts,
                            position: self.position,
                            span: self.span,
                        },
                    )?,
                    _ => {
                        return Err(S::Error::custom(
                            "message patch content must be text or a parts array",
                        ));
                    }
                }
            } else {
                map.serialize_entry(name, value)?;
            }
        }
        map.end()
    }
}

struct LocatedParts<'a> {
    parts: &'a [Value],
    position: &'a Cell<usize>,
    span: &'a Cell<Option<(usize, usize)>>,
}

impl Serialize for LocatedParts<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let start = self.position.get();
        let mut sequence = serializer.serialize_seq(Some(self.parts.len()))?;
        for part in self.parts {
            sequence.serialize_element(part)?;
        }
        let result = sequence.end()?;
        let end = self.position.get();
        if !start.checked_add(2).is_some_and(|minimum| end >= minimum) {
            return Err(S::Error::custom("message array boundaries are unavailable"));
        }
        self.span.set(Some((start + 1, end - 1)));
        Ok(result)
    }
}

struct LocatedText<'a> {
    text: &'a str,
    position: &'a Cell<usize>,
    span: &'a Cell<Option<(usize, usize)>>,
}

impl Serialize for LocatedText<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let start = self.position.get();
        let result = serializer.serialize_str(self.text)?;
        let end = self.position.get();
        if !start.checked_add(2).is_some_and(|minimum| end >= minimum) {
            return Err(S::Error::custom(
                "message string boundaries are unavailable",
            ));
        }
        self.span.set(Some((start + 1, end - 1)));
        Ok(result)
    }
}

pub(super) fn has_patch_carrier(message: &Value) -> bool {
    matches!(
        message.get("content"),
        Some(Value::String(_) | Value::Array(_))
    )
}

fn content_span(message: &Value, wire: &[u8]) -> Result<Range<usize>> {
    let message = message
        .as_object()
        .ok_or_else(|| invalid("message patch source is not an object"))?;
    let position = Cell::new(0);
    let span = Cell::new(None);
    serde_json::to_writer(
        Verifier {
            wire,
            position: &position,
        },
        &LocatedMessage {
            message,
            position: &position,
            span: &span,
        },
    )?;
    if position.get() != wire.len() {
        return Err(invalid("endpoint appended bytes to patch carrier"));
    }
    let (start, end) = span
        .get()
        .ok_or_else(|| invalid("message patch content carrier is missing"))?;
    Ok(start..end)
}

fn invalid(message: &str) -> DatasetError {
    DatasetError::Validation(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn array_edges_are_structural_and_preserve_every_original_part() {
        for parts in [
            json!([]),
            json!([{"type":"image_url","image_url":{"url":"https://example.invalid/a.png","text":"decoy"}}]),
            json!([
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA==","text":"decoy"}},
                {"type":"text","text":"🦀\\\"\n[rid:000000000000]"},
                {"type":"text","text":"second text", "extra":{"text":"nested decoy"}}
            ]),
        ] {
            let message = json!({"role":"user","content":parts,"extra":{"content":"decoy"}});
            let wire = serde_json::to_vec(&message).unwrap();
            let span = content_span(&message, &wire).unwrap();
            let encoded = serde_json::to_vec(&parts).unwrap();
            assert_eq!(&wire[span.clone()], &encoded[1..encoded.len() - 1]);
            assert!(super::has_patch_carrier(&message));
            assert!(verify(&message, &wire).is_ok());
            assert_eq!(wire[span.start - 1], b'[');
            assert_eq!(wire[span.end], b']');
            let mut changed = message.clone();
            changed["content"] = json!([{"type":"text","text":"changed endpoint wire"}]);
            assert!(content_span(&message, &serde_json::to_vec(&changed).unwrap()).is_err());
            let mut appended = wire;
            appended.push(b' ');
            assert!(content_span(&message, &appended).is_err());
        }
    }

    #[test]
    fn scalar_positions_are_structural_and_fail_on_changed_wire() {
        for text in ["", "🦀\\\"\n", "[rid:000000000000]", "content"] {
            let message = json!({"content": text, "role": "user", "extra": {"content": "decoy"}});
            let wire = serde_json::to_vec(&message).unwrap();
            let span = content_span(&message, &wire).unwrap();
            let encoded = serde_json::to_vec(text).unwrap();
            assert_eq!(&wire[span], &encoded[1..encoded.len() - 1]);
            assert!(verify(&message, &wire).is_ok());
            let mut changed = wire.clone();
            changed.push(b' ');
            assert!(content_span(&message, &changed).is_err());
            assert!(verify(&message, &changed).is_err());
            assert!(content_span(&message, br#"{"content":"different","role":"user"}"#).is_err());
        }
        for message in [
            json!({"role":"user"}),
            json!({"role":"user","content":null}),
            json!({"role":"user","content":17}),
            json!({"role":"user","content":{"text":"not a carrier"}}),
            json!([]),
        ] {
            let wire = serde_json::to_vec(&message).unwrap();
            assert!(content_span(&message, &wire).is_err());
        }
    }
}
