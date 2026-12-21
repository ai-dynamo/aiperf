// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declarative request-body plans and the shared JSON materializer.
//!
//! An endpoint declares a [`BodyPlan`]: an ordered list of named fields whose values are
//! either endpoint-generated literal scalars/structs or *segment handles* into
//! the frozen [`SegmentStore`]. A single shared [`JsonBodyMaterializer`] walks
//! the plan and concatenates pre-serialized segment bytes into the one
//! contiguous `Full<Bytes>` request body — **zero content re-serialize**.
//!
//! A plan of `Fields([("messages", Segments(handles))])` produces
//! `{"messages":[...],<override tail>}` byte-identically to
//! [`build_message_body_from_wires`](crate::segment_store::materialize::build_message_body_from_wires),
//! and a [`BodyPlan::Raw`] plan preserves a complete `raw_payload`. The endpoint
//! declares shape with segment slots; it never touches commas, brackets, or content
//! serialization.
//!
//! Materialization is a push: [`emit`] plays a plan into a [`BodyEmitter`], one
//! implementation per wire format, and [`JsonEmitter`] is the JSON one. That is
//! the seam a transport which does not speak JSON uses to consume the plan's
//! structure directly — protobuf-wire endpoints (KServe V2 / Riva) read the same
//! segments through their codec rather than splicing bytes, see
//! `transport::grpc` — instead of assembling JSON only to parse it back.

use super::{
    BodyPlan, FieldName, FieldProgram, FieldValue, PreparedWsOperation, RequestBindings,
    RequestBody,
};

use std::borrow::Cow;

use bytes::{BufMut, Bytes, BytesMut};
use serde_json::Value;
use smallvec::SmallVec;

use crate::model::exchange::endpoint::{CurrentTurnBoundary, Handle};
use crate::model::exchange::transport::LiteralValue;
use crate::segment_store::error::{SegmentError, SegmentResult as Result};
use crate::segment_store::materialize::{
    Overrides, message_wire, splice_raw_object, validate_object_slice,
};
use crate::segment_store::program::emission::ProgramEmission;
use crate::segment_store::program::{BodySink, ByteView};
use crate::segment_store::segment::{ContentKind, SegmentStore};

mod program_sink;
pub use program_sink::{emit_program_contiguous, emit_program_to_sink, program_body_len};

/// Two programs are equal when they declare the same fields; `exact_len` is a
/// derived cache of the field list and `current_turn_boundary` is per-turn
/// dispatch provenance, so neither is part of the plan's identity.
impl PartialEq for FieldProgram {
    fn eq(&self, other: &Self) -> bool {
        self.fields == other.fields
    }
}

impl Default for FieldProgram {
    fn default() -> Self {
        Self::new()
    }
}

impl FieldProgram {
    /// The `{`/`}` an empty program still materializes to.
    const BRACE_BYTES: usize = 2;

    /// Start an empty program.
    pub fn new() -> Self {
        Self {
            fields: SmallVec::new(),
            exact_len: Some(Self::BRACE_BYTES),
            current_turn_boundary: None,
        }
    }

    /// Borrow the declared fields in order.
    pub fn fields(&self) -> &[(FieldName, FieldValue)] {
        &self.fields
    }

    /// Mutate declared fields, invalidating any cached serialized length.
    pub fn fields_mut(&mut self) -> &mut [(FieldName, FieldValue)] {
        self.exact_len = None;
        &mut self.fields
    }

    /// How many trailing items of the message array belong to the current
    /// turn, plus the merge details a continuation rewrite must undo, when the
    /// endpoint recorded that provenance.
    pub fn current_turn_boundary(&self) -> Option<&CurrentTurnBoundary> {
        self.current_turn_boundary.as_ref()
    }

    /// Record how many trailing items of the message array belong to the
    /// current turn.
    pub fn set_current_turn_boundary(&mut self, boundary: CurrentTurnBoundary) {
        self.current_turn_boundary = Some(boundary);
    }

    /// Take the current-turn boundary out of this program.
    pub fn take_current_turn_boundary(&mut self) -> Option<CurrentTurnBoundary> {
        self.current_turn_boundary.take()
    }

    /// The exact serialized length of this program's body without any
    /// per-dispatch override tail, when it does not depend on a segment store.
    pub fn exact_len(&self) -> Option<usize> {
        self.exact_len
    }

    /// Append a field, extending the hint by the new entry plus its separator.
    fn push(&mut self, name: FieldName, value: FieldValue) {
        let separator = usize::from(!self.fields.is_empty());
        self.exact_len = self
            .exact_len
            .zip(entry_len(&name, &value))
            .map(|(current, entry)| current + separator + entry);
        self.fields.push((name, value));
    }

    /// Replace an existing field's value in place, or append when absent.
    fn set(&mut self, name: FieldName, value: FieldValue) {
        match self.position(&name) {
            Some(index) => self.replace_at(index, value),
            None => self.push(name, value),
        }
    }

    /// Index of a declared field by name.
    fn position(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|(field, _)| field == name)
    }

    /// Replace one field's value in place, preserving field order.
    ///
    /// The hint moves by the difference between the two values. When the
    /// replaced value's length was unknown (a store-dependent segment) the
    /// difference is unknowable, so the whole hint is rebuilt — that value may
    /// have been the only thing making the program store-dependent.
    fn replace_at(&mut self, index: usize, value: FieldValue) {
        let previous = value_len(&self.fields[index].1);
        let replacement = value_len(&value);
        self.fields[index].1 = value;
        match (previous, replacement) {
            (Some(previous), Some(replacement)) => {
                // `current` folded `previous` in, so the subtraction is in range;
                // checked arithmetic degrades a future invariant break to a
                // dropped hint rather than a wrapped, absurd reservation.
                self.exact_len = self
                    .exact_len
                    .and_then(|current| current.checked_add(replacement))
                    .and_then(|total| total.checked_sub(previous));
            }
            (Some(_), None) => self.exact_len = None,
            (None, _) => self.recompute(),
        }
    }

    /// Rebuild `exact_len` from the current field list.
    fn recompute(&mut self) {
        let separators = self.fields.len().saturating_sub(1);
        self.exact_len = self
            .fields
            .iter()
            .try_fold(Self::BRACE_BYTES + separators, |total, (name, value)| {
                entry_len(name, value).map(|entry| total + entry)
            });
    }
}

/// The bytes one field contributes: the JSON-escaped name, colon, and value.
fn entry_len(name: &FieldName, value: &FieldValue) -> Option<usize> {
    value_len(value).map(|value| field_name_len(name) + 1 + value)
}

fn field_name_len(name: &str) -> usize {
    2 + name
        .bytes()
        .map(|byte| match byte {
            b'"' | b'\\' | b'\x08' | b'\x0c' | b'\n' | b'\r' | b'\t' => 2,
            0..=0x1f => 6,
            _ => 1,
        })
        .sum::<usize>()
}

/// The serialized bytes one field value contributes, or `None` when the length
/// depends on a segment store this program does not hold.
fn value_len(value: &FieldValue) -> Option<usize> {
    match value {
        // The wire was serialized when the value was bound, so its exact length
        // is free here and the write path splices it rather than re-serializing.
        FieldValue::Literal(literal) => literal.wire().map(Bytes::len),
        // A single pre-serialized wire, like a literal but without a bound Value.
        FieldValue::Wire(wire) => Some(wire.len()),
        // A reserved slot has no serialization, so a program still holding one
        // has no length — materializing it errors rather than producing a body.
        FieldValue::Segment(_)
        | FieldValue::Segments(_)
        | FieldValue::Reserved
        | FieldValue::OutputTokenLimit => None,
        FieldValue::Wires(wires) => Some(array_len(wires.iter().map(Bytes::len), wires.len())),
    }
}

/// `[`, the elements, the commas between them, and `]`.
fn array_len(elements: impl Iterator<Item = usize>, count: usize) -> usize {
    2 + elements.sum::<usize>() + count.saturating_sub(1)
}

impl BodyPlan {
    /// Start an empty named-field plan.
    pub fn new() -> Self {
        Self::Fields(FieldProgram::new())
    }

    /// Construct a plan wrapping a complete prebuilt body.
    pub fn raw(handle: Handle) -> Self {
        Self::Raw(handle)
    }

    // Field builders are only reachable off `new()` (a `Fields` plan); a `Raw`
    // plan is a no-op sink since it carries no named fields.
    fn push(mut self, name: FieldName, value: FieldValue) -> Self {
        if let Self::Fields(program) = &mut self {
            program.push(name, value);
        }
        self
    }

    /// Declare an ordered message array of stored segments (`"name":[seg,…]`).
    pub fn array(
        self,
        name: impl Into<FieldName>,
        handles: impl IntoIterator<Item = Handle>,
    ) -> Self {
        self.push(
            name.into(),
            FieldValue::Segments(handles.into_iter().collect()),
        )
    }

    /// Declare an ordered message array of already-serialized wires — dynamic or
    /// live-continuation content not interned in the frozen store.
    pub fn wire_array(
        self,
        name: impl Into<FieldName>,
        wires: impl IntoIterator<Item = Bytes>,
    ) -> Self {
        self.push(name.into(), FieldValue::Wires(wires.into_iter().collect()))
    }

    /// Declare a single content segment field (`"name":<segment wire>`).
    pub fn segment(self, name: impl Into<FieldName>, handle: Handle) -> Self {
        self.push(name.into(), FieldValue::Segment(handle))
    }

    /// Declare a single pre-serialized wire value (`"name":<wire>`).
    ///
    /// The wire must be a complete JSON value; the emitter splices it verbatim
    /// without re-serializing. Distinct from [`segment`](Self::segment), which
    /// needs a store lookup, and [`wire_array`](Self::wire_array), which builds
    /// a comma-separated array of elements.
    pub fn wire_field(self, name: impl Into<FieldName>, wire: Bytes) -> Self {
        self.push(name.into(), FieldValue::Wire(wire))
    }

    /// Declare a single content segment field only when present.
    pub fn opt_segment(self, name: impl Into<FieldName>, handle: Option<Handle>) -> Self {
        match handle {
            Some(handle) => self.segment(name, handle),
            None => self,
        }
    }

    /// Declare a literal endpoint-generated value.
    pub fn literal(self, name: impl Into<FieldName>, value: Value) -> Self {
        self.push(name.into(), FieldValue::Literal(LiteralValue::new(value)))
    }

    /// Declare a literal string field.
    pub fn str(self, name: impl Into<FieldName>, value: impl Into<String>) -> Self {
        self.literal(name, Value::String(value.into()))
    }

    /// Declare a literal integer field.
    pub fn int(self, name: impl Into<FieldName>, value: u32) -> Self {
        self.literal(name, Value::from(value))
    }

    /// Declare a literal boolean field.
    pub fn bool(self, name: impl Into<FieldName>, value: bool) -> Self {
        self.literal(name, Value::Bool(value))
    }

    /// Convert non-empty top-level arrays of objects to spliceable wires; retain
    /// all other values as literals.
    ///
    /// Returns serialization errors from array elements unchanged.
    pub fn from_object(
        object: &serde_json::Map<String, Value>,
    ) -> std::result::Result<Self, serde_json::Error> {
        Self::from_entries(
            object
                .iter()
                .map(|(key, value)| (Cow::Owned(key.clone()), value.clone())),
            &[],
        )
    }

    /// The one bridge both ownership contracts share.
    ///
    /// `reserved` names are emitted as [`Reserved`](FieldValue::Reserved) slots
    /// directly: their placeholder value exists only to fix the field's ordinal
    /// position, and the caller discards it, so it is never serialized.
    fn from_entries(
        entries: impl Iterator<Item = (FieldName, Value)>,
        reserved: &[&str],
    ) -> std::result::Result<Self, serde_json::Error> {
        let mut plan = Self::new();
        for (name, value) in entries {
            if reserved.iter().any(|reserved| *reserved == name.as_ref()) {
                plan = plan.push(name, FieldValue::Reserved);
                continue;
            }
            match value {
                Value::Array(elements)
                    if !elements.is_empty() && elements.iter().all(Value::is_object) =>
                {
                    // Right-size before `Bytes::from`, exactly as `LiteralValue::new`
                    // does: `to_vec` leaves capacity slack that the `Vec` path would
                    // both retain and pay a `Shared` allocation for. These wires are
                    // held for the run by every cached chat/embeddings plan, so the
                    // slack is retained per message rather than per body.
                    let wires = elements
                        .iter()
                        .map(|element| {
                            serde_json::to_vec(element)
                                .map(|bytes| Bytes::from(bytes.into_boxed_slice()))
                        })
                        .collect::<std::result::Result<SmallVec<[Bytes; 1]>, _>>()?;
                    plan = plan.push(name, FieldValue::Wires(wires));
                }
                other => plan = plan.push(name, FieldValue::Literal(LiteralValue::new(other))),
            }
        }
        Ok(plan)
    }

    /// Build a plan from an object, converting each named field to an unfilled
    /// [`Reserved`](FieldValue::Reserved) slot.
    ///
    /// The object's entry for a reserved name exists only to fix that field's
    /// ordinal position; its value is discarded. Every reserved name must be
    /// present — a name the object never declared is an error here rather than
    /// a body silently missing that field, which is what a dialect that forgot
    /// or misspelled its position marker would dispatch.
    pub fn from_object_reserving(
        object: &serde_json::Map<String, Value>,
        reserved: &[&str],
    ) -> Result<Self> {
        let plan = Self::from_entries(
            object
                .iter()
                .map(|(key, value)| (Cow::Owned(key.clone()), value.clone())),
            reserved,
        )
        .map_err(|error| SegmentError::InvalidWire(error.to_string()))?;
        Self::require_reserved(plan, reserved)
    }

    /// Consuming counterpart of [`from_object_reserving`].
    ///
    /// Every key and literal value moves into the plan instead of being cloned,
    /// and a reserved field's placeholder value is never serialized at all.
    pub fn from_object_reserving_owned(
        object: serde_json::Map<String, Value>,
        reserved: &[&str],
    ) -> Result<Self> {
        let plan = Self::from_entries(
            object
                .into_iter()
                .map(|(key, value)| (Cow::Owned(key), value)),
            reserved,
        )
        .map_err(|error| SegmentError::InvalidWire(error.to_string()))?;
        Self::require_reserved(plan, reserved)
    }

    /// Refuse a reservation the payload gave no position to hold.
    fn require_reserved(plan: Self, reserved: &[&str]) -> Result<Self> {
        let Self::Fields(program) = &plan else {
            // `from_entries` builds only `Fields`; the other plans carry no
            // named fields and so can reserve nothing.
            return Ok(plan);
        };
        for name in reserved {
            if program.position(name).is_none() {
                return Err(SegmentError::ReservedField(format!(
                    "cannot reserve {name:?}: the payload declares no such field, \
                     so it has no position to hold"
                )));
            }
        }
        Ok(plan)
    }

    /// Replace one compiled numeric field with the node's per-turn generation cap.
    /// The field keeps its original position and requires an explicit dispatch binding.
    pub fn reserve_output_token_limit(&mut self, name: &str) -> Result<()> {
        let Self::Fields(program) = self else {
            return Err(SegmentError::ReservedField(
                "a whole-body plan has no numeric field".into(),
            ));
        };
        let index = program
            .fields()
            .iter()
            .position(|(field, _)| field.as_ref() == name)
            .ok_or_else(|| {
                SegmentError::ReservedField(format!("output token field {name:?} is absent"))
            })?;
        if !matches!(&program.fields()[index].1, FieldValue::Literal(value) if value.value().as_u64().is_some_and(|value| u32::try_from(value).is_ok()))
        {
            return Err(SegmentError::ReservedField(format!(
                "output token field {name:?} is not a compiled u32"
            )));
        }
        program.replace_at(index, FieldValue::OutputTokenLimit);
        Ok(())
    }

    /// Move a compiled wire array out of its field, leaving a prompt reservation
    /// at the same position. Only composition may detach these static wires.
    pub fn take_wire_array(&mut self, name: &str) -> Result<SmallVec<[Bytes; 1]>> {
        let Self::Fields(program) = self else {
            return Err(SegmentError::ReservedField(
                "a whole body has no wire array".into(),
            ));
        };
        let index = program
            .position(name)
            .ok_or_else(|| SegmentError::ReservedField(format!("wire array {name:?} is absent")))?;
        match std::mem::replace(&mut program.fields[index].1, FieldValue::Reserved) {
            FieldValue::Wires(wires) => {
                program.exact_len = None;
                Ok(wires)
            }
            other => {
                program.fields[index].1 = other;
                Err(SegmentError::ReservedField(format!(
                    "field {name:?} is not a compiled wire array"
                )))
            }
        }
    }

    /// Detach a token array's exact interior bytes, reserving its field in place.
    ///
    /// Only nonempty arrays of unsigned token IDs are accepted. Whitespace inside the
    /// brackets is preserved; bytes outside them are refused rather than silently
    /// normalized by the enclosing program emitter.
    pub fn take_token_array(&mut self, name: &str) -> Result<Bytes> {
        let Self::Fields(program) = self else {
            return Err(SegmentError::ReservedField(
                "a whole body has no token array".into(),
            ));
        };
        let index = program.position(name).ok_or_else(|| {
            SegmentError::ReservedField(format!("token array {name:?} is absent"))
        })?;
        let wire = match &program.fields[index].1 {
            FieldValue::Wire(wire) => wire.clone(),
            FieldValue::Literal(value) => match value.wire() {
                Some(wire) => wire.clone(),
                None => Bytes::from(
                    serde_json::to_vec(value.value())
                        .map_err(|error| SegmentError::InvalidWire(error.to_string()))?,
                ),
            },
            _ => {
                return Err(SegmentError::ReservedField(format!(
                    "field {name:?} is not a compiled token array"
                )));
            }
        };
        if wire.first() != Some(&b'[') || wire.last() != Some(&b']') {
            return Err(SegmentError::ReservedField(format!(
                "token array {name:?} is not bracket-delimited"
            )));
        }
        let ids = serde_json::from_slice::<Vec<u32>>(&wire)
            .map_err(|error| SegmentError::InvalidWire(error.to_string()))?;
        if ids.is_empty() {
            return Err(SegmentError::ReservedField(format!(
                "token array {name:?} must be nonempty"
            )));
        }
        program.replace_at(index, FieldValue::Reserved);
        Ok(wire.slice(1..wire.len() - 1))
    }

    /// Bind numeric slots for structure-consuming transports and ordinary payloads.
    /// Program emission instead borrows the same values without modifying the plan.
    pub fn bind_request(&mut self, bindings: &RequestBindings) -> Result<()> {
        if let Self::Fields(program) = self {
            for index in 0..program.fields().len() {
                if matches!(program.fields()[index].1, FieldValue::OutputTokenLimit) {
                    let value = output_token_limit(bindings)?;
                    program.replace_at(index, FieldValue::Literal(LiteralValue::new(value.into())));
                }
            }
        }
        Ok(())
    }

    /// Fill a [`Reserved`](FieldValue::Reserved) slot with pre-serialized wires,
    /// in the position the slot was reserved at.
    ///
    /// Errors when the plan reserved no slot under `name`, or when the named
    /// field is not a reserved slot (already filled, or a plain value). That is
    /// a dialect that dropped, misspelled, or reordered its reservation — a code
    /// defect, unreachable for any correct dialect and independent of the
    /// dataset, so failing hard is safe.
    ///
    /// An **empty** `wires` list is deliberately *not* an error, because unlike
    /// the above it is data-dependent. A Responses turn whose recorded output
    /// items are all replay-unsafe (`reasoning`, `web_search_call`, …) lowers to
    /// zero wires, and one such conversation inside an otherwise healthy dataset
    /// must not take the whole run down. The field materializes as `[]` —
    /// byte-identical to what the preceding empty-array placeholder dispatched —
    /// so the request is recorded as the server rejection it has always been and
    /// issuance continues. The warning is what makes that case loud; it fires
    /// once per affected turn, bounded by the failures already being recorded.
    #[must_use = "an unhandled fill failure leaves the slot unfilled and the body unbuildable"]
    pub fn fill_reserved(&mut self, name: &str, wires: SmallVec<[Bytes; 1]>) -> Result<()> {
        let Self::Fields(program) = self else {
            return Err(SegmentError::ReservedField(format!(
                "cannot fill reserved field {name:?}: this plan carries no named fields"
            )));
        };
        let index = program
            .position(name)
            .filter(|index| matches!(program.fields()[*index], (_, FieldValue::Reserved)));
        let Some(index) = index else {
            return Err(SegmentError::ReservedField(format!(
                "cannot fill {name:?}: the plan reserved no slot under that name"
            )));
        };
        if wires.is_empty() {
            tracing::warn!(
                field = name,
                "message array lowered to zero elements; dispatching an empty array, \
                 which the endpoint will reject"
            );
        }
        program.replace_at(index, FieldValue::Wires(wires));
        Ok(())
    }

    /// Borrow a top-level literal field's value by name.
    pub fn literal_field(&self, name: &str) -> Option<&Value> {
        match self {
            Self::Fields(program) => program
                .fields
                .iter()
                .find_map(|(field, value)| match value {
                    FieldValue::Literal(literal) if field == name => Some(literal.value()),
                    _ => None,
                }),
            Self::Raw(_) | Self::Prebuilt(_) => None,
        }
    }

    /// Whether `name` is an unfilled prompt reservation in this named-field plan.
    pub fn has_reserved_field(&self, name: &str) -> bool {
        match self {
            Self::Fields(program) => program
                .position(name)
                .is_some_and(|index| matches!(program.fields()[index].1, FieldValue::Reserved)),
            Self::Raw(_) | Self::Prebuilt(_) => false,
        }
    }

    /// Whether a named-field plan declares `name`, regardless of its value representation.
    pub fn has_field(&self, name: &str) -> bool {
        match self {
            Self::Fields(program) => program.position(name).is_some(),
            Self::Raw(_) | Self::Prebuilt(_) => false,
        }
    }

    /// The requested sequence count (`n` times batched completions prompts)
    /// this plan's body carries.
    ///
    /// Mirrors the payload extractor exactly: an absent, non-integer, or
    /// non-positive `n` means one, and a positive integer above one is the
    /// count. A nonempty `prompt` list whose elements are all strings or lists
    /// is a batch; a flat token-id list is one prompt. `None` means this plan's
    /// representation cannot establish the value — a whole-body
    /// [`Raw`](Self::Raw) or [`Prebuilt`](Self::Prebuilt) plan, or an `n` or
    /// `prompt` field whose value is not a readable literal — so a caller must
    /// fall back to decoding the serialized body.
    ///
    /// Duplicate `n` and `prompt` fields agree with the serialized body:
    /// `serde_json` keeps the last value on a repeated key, so this reads the
    /// last of each rather than the first. Producers normally build a `Fields`
    /// plan from a [`serde_json::Map`] (`from_object`, `from_object_reserving`),
    /// which cannot hold a repeated key, but the public builders
    /// ([`literal`](Self::literal), [`int`](Self::int),
    /// [`wire_field`](Self::wire_field)) append through `push` without an
    /// upsert, so a builder chain can produce one. Reading the last entry keeps
    /// the two in agreement; a last field that is not a readable literal still
    /// returns `None` so the caller falls back to decoding.
    pub fn num_choices(&self) -> Option<u64> {
        let Self::Fields(program) = self else {
            return None;
        };
        let n = match program.fields.iter().rposition(|(field, _)| field == "n") {
            None => 1,
            Some(index) => match &program.fields[index].1 {
                FieldValue::Literal(literal) => {
                    literal.value().as_u64().filter(|n| *n > 1).unwrap_or(1)
                }
                _ => return None,
            },
        };
        let num_prompts = match program
            .fields
            .iter()
            .rposition(|(field, _)| field == "prompt")
        {
            None => 1,
            Some(index) => match &program.fields[index].1 {
                FieldValue::Literal(literal) => literal
                    .value()
                    .as_array()
                    .filter(|prompt| {
                        !prompt.is_empty()
                            && prompt
                                .iter()
                                .all(|item| item.is_string() || item.is_array())
                    })
                    .map_or(1, |prompt| u64::try_from(prompt.len()).unwrap_or(u64::MAX)),
                _ => return None,
            },
        };
        Some(n.saturating_mul(num_prompts))
    }

    /// How many trailing items of the message array belong to the current
    /// turn, plus the merge details a continuation rewrite must undo, when the
    /// endpoint recorded that provenance.
    ///
    /// Only a [`Fields`](Self::Fields) plan carries it: a [`Raw`](Self::Raw) or
    /// [`Prebuilt`](Self::Prebuilt) body has no per-turn structure to record.
    pub fn current_turn_boundary(&self) -> Option<&CurrentTurnBoundary> {
        match self {
            Self::Fields(program) => program.current_turn_boundary(),
            Self::Raw(_) | Self::Prebuilt(_) => None,
        }
    }

    /// Record how many trailing items of the message array belong to the
    /// current turn.
    ///
    /// A non-[`Fields`](Self::Fields) plan has no message array to describe, so
    /// this is a no-op there rather than a silent lie about a body it cannot
    /// carry.
    pub fn set_current_turn_boundary(&mut self, boundary: CurrentTurnBoundary) {
        if let Self::Fields(program) = self {
            program.set_current_turn_boundary(boundary);
        }
    }

    /// Take the current-turn boundary out of the plan.
    ///
    /// The boundary belongs to one authored turn, not to a body that several
    /// turns can share, so a caller that interns the plan as a reusable
    /// envelope removes it rather than baking one turn's provenance into the
    /// shared identity.
    pub fn take_current_turn_boundary(&mut self) -> Option<CurrentTurnBoundary> {
        match self {
            Self::Fields(program) => program.take_current_turn_boundary(),
            Self::Raw(_) | Self::Prebuilt(_) => None,
        }
    }

    /// Field names whose value can differ per dispatch (`effective_from_plan`
    /// reads these out of the plan literals). A plan carrying any of them cannot
    /// be collapsed to a single prebuilt body.
    const PER_DISPATCH_LITERALS: [&'static str; 5] = [
        "model",
        "stream",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
    ];

    /// Collapse a fully-static `Fields` plan into a single [`Prebuilt`](BodyPlan::Prebuilt)
    /// body, serialized once here, so dispatch clones it instead of re-splicing.
    ///
    /// Returns `self` unchanged when collapsing would not be byte-exact: a
    /// streaming-capable endpoint (whose `stream` flag `effective_from_plan` may
    /// toggle per dispatch), a plan carrying any `PER_DISPATCH_LITERALS`
    /// (`model`/`max_tokens`/…), or a non-`Fields` plan. The scheduled path that
    /// consumes precomputed plans always dispatches with empty overrides, so a
    /// collapsed body needs no per-dispatch mutation.
    pub fn prebuilt_if_static(self, supports_streaming: bool) -> Self {
        let collapsible = !supports_streaming
            && matches!(&self, Self::Fields(_))
            && Self::PER_DISPATCH_LITERALS
                .iter()
                .all(|field| self.literal_field(field).is_none());
        if !collapsible {
            return self;
        }
        match self.materialize_standalone() {
            Ok(bytes) => Self::Prebuilt(bytes),
            // A body that will not materialize now would fail identically at
            // dispatch; leave the plan so the live path surfaces the error.
            Err(_) => self,
        }
    }

    /// Set a top-level literal field: replace in place if the name already
    /// exists (position preserved), else append — the insertion-order semantics
    /// of `serde_json::Map::insert`, so dispatch overrides fold in byte-for-byte.
    pub fn set_literal(&mut self, name: impl Into<FieldName>, value: Value) {
        if let Self::Fields(program) = self {
            program.set(name.into(), FieldValue::Literal(LiteralValue::new(value)));
        }
    }

    /// Fold per-dispatch [`Overrides`] into the plan's literal fields with the
    /// same in-place/append semantics `merge_overrides` applies to a JSON object,
    /// so materialization matches an object merge byte-for-byte.
    pub fn merge_overrides(&mut self, overrides: &Overrides) {
        for (name, value) in overrides.fields() {
            self.set_literal(Cow::Owned(name.clone()), value.clone());
        }
    }

    /// Materialize a plan that references no stored segments (only literals and
    /// inline wires).
    pub fn materialize_standalone(&self) -> Result<Bytes> {
        let store = crate::segment_store::layered::LayeredSegmentStore::default();
        JsonBodyMaterializer::materialize(self, &store, &Overrides::new())
    }

    /// Whether materializing this plan needs no segment store.
    ///
    /// A store-free plan can be carried past the point where the store is no
    /// longer reachable — the dispatch boundary — and still materialize, which
    /// is what [`RequestBody::planned`] checks before admitting one.
    /// [`Raw`](Self::Raw) addresses its body by handle and so is never
    /// store-free; [`Prebuilt`](Self::Prebuilt) already holds its bytes; a
    /// [`Fields`](Self::Fields) program is store-free exactly when no field
    /// value resolves through a handle.
    pub fn is_store_free(&self) -> bool {
        match self {
            Self::Raw(_) => false,
            Self::Prebuilt(_) => true,
            Self::Fields(program) => program.fields().iter().all(|(_, value)| {
                !matches!(value, FieldValue::Segment(_) | FieldValue::Segments(_))
            }),
        }
    }
}

impl RequestBody {
    /// Wrap assembled bytes.
    pub fn wire(bytes: Bytes) -> Self {
        Self::Wire(bytes)
    }

    /// Retain a completed body under one pin for vectored transport dispatch.
    pub fn views(mut body: crate::segment_store::program::body::VectoredBody) -> Result<Self> {
        if let Some(bytes) = body.take_contiguous() {
            return Ok(Self::Wire(bytes));
        }
        crate::model::exchange::transport::body_views::PinnedBody::new(std::sync::Arc::new(body))
            .map(Self::Views)
            .map_err(|error| SegmentError::Validation(error.into()))
    }

    /// Wrap a store-free plan, rejecting any plan that would need a segment
    /// store the transport does not have.
    pub fn planned(plan: std::sync::Arc<BodyPlan>) -> Result<Self> {
        if !plan.is_store_free() {
            return Err(SegmentError::Validation(
                "a handle-addressed plan cannot cross the dispatch boundary".into(),
            ));
        }
        Ok(Self::Plan(plan))
    }

    /// The retained program, when this body kept one.
    pub fn plan(&self) -> Option<&BodyPlan> {
        match self {
            Self::Plan(plan) => Some(plan),
            _ => None,
        }
    }

    /// The complete WebSocket application-message plan, when selected.
    pub fn websocket(&self) -> Option<&PreparedWsOperation> {
        match self {
            Self::WebSocket(plan) => Some(plan),
            _ => None,
        }
    }

    /// Assemble JSON bytes. [`Wire`](Self::Wire) returns a refcount clone;
    /// [`Plan`](Self::Plan) runs the JSON emitter against the empty store its
    /// store-freeness guarantees. Used by dispatch, record capture,
    /// `inputs.json`, and dry-run fabrication.
    pub fn to_wire(&self) -> Result<Bytes> {
        match self {
            Self::Wire(bytes) => Ok(bytes.clone()),
            Self::Views(body) => Ok(body.to_wire()),
            Self::Plan(plan) => plan.materialize_standalone(),
            Self::WebSocket(_) => Err(SegmentError::Validation(
                "a WebSocket request body cannot be materialized as HTTP wire bytes".into(),
            )),
            // Right-sized before `Bytes::from` for the same reason
            // `LiteralValue::new` does it: the `Vec` path otherwise retains the
            // doubling slack and pays a `Shared` allocation.
            Self::Value(value) => Ok(Bytes::from(
                serde_json::to_vec(value.as_ref())
                    .map_err(|e| SegmentError::InvalidWire(e.to_string()))?
                    .into_boxed_slice(),
            )),
        }
    }

    /// Preserve pinned views for a byte-oriented transport; encode other forms once.
    pub fn into_wire_body(self) -> Result<crate::model::exchange::transport::body_views::WireBody> {
        match self {
            Self::Wire(bytes) => Ok(bytes.into()),
            Self::Views(body) => Ok(body.into()),
            other => other.into_wire().map(Into::into),
        }
    }

    /// Assemble the wire bytes, consuming the body. Byte-identical to
    /// [`to_wire`](Self::to_wire) by construction: only [`Wire`](Self::Wire) is
    /// answered here, and every other arm delegates rather than restating its
    /// emitter, so the two accessors cannot drift.
    ///
    /// The [`Wire`](Self::Wire) arm returns its `Bytes` by move, avoiding the
    /// `Shared` promotion a clone would force — a `BytesMut::freeze()`-derived
    /// body has `len == capacity` and so rides the promotable vtable, making
    /// that first clone a 24-byte heap allocation rather than a refcount bump.
    ///
    /// The saving is only banked where the moved handle is the *sole* handle.
    /// A caller that takes a second handle afterwards pays the promotion there
    /// instead, and nets a refcount inc/dec pair rather than an allocation.
    /// Prefer this at call sites that own the `Request` they destructured;
    /// [`to_wire`](Self::to_wire) stays for borrowed callers.
    ///
    /// `Request`: `crate::request_execution::dispatch::Request`
    pub fn into_wire(self) -> Result<Bytes> {
        match self {
            Self::Wire(bytes) => Ok(bytes),
            // `Plan` and `Value` read through `&self` regardless, so delegating
            // compiles to the same code as restating them and keeps the
            // right-sizing rationale documented in exactly one place. Matched by
            // name rather than `_` so a future owned-bytes variant fails to
            // compile here instead of silently taking the cloning path.
            other @ (Self::Views(_) | Self::Plan(_) | Self::Value(_) | Self::WebSocket(_)) => {
                other.to_wire()
            }
        }
    }
}

impl Default for BodyPlan {
    fn default() -> Self {
        Self::new()
    }
}

/// What the driver knows about a body's finished length before it is emitted.
///
/// A byte-buffer emitter reserves from this and allocates exactly once; an
/// emitter that builds a structured value ignores it entirely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeHint {
    /// The exact serialized byte length of the finished body, override tail
    /// included. A JSON emitter that reserves this never reallocates and
    /// retains no slack, and can assert the finished buffer against it.
    Exact(usize),
    /// A rough guess, used when a store-dependent
    /// [`Segment`](FieldValue::Segment) or [`Segments`](FieldValue::Segments)
    /// value makes the exact length unknowable without resolving the store.
    Estimated(usize),
}

impl SizeHint {
    /// The byte count to reserve, exact or estimated.
    pub fn capacity(self) -> usize {
        match self {
            Self::Exact(bytes) | Self::Estimated(bytes) => bytes,
        }
    }

    /// The exact length when known, for a post-write assertion.
    pub fn exact(self) -> Option<usize> {
        match self {
            Self::Exact(bytes) => Some(bytes),
            Self::Estimated(_) => None,
        }
    }
}

/// A wire-format sink a [`BodyPlan`] is played into.
///
/// One implementation per wire format. [`emit`] drives the plan through it in
/// field order, pushing each value exactly once; nothing intermediate is
/// buffered, so a transport that does not speak JSON never assembles JSON it
/// will not send. Statically dispatched — no vtable on the dispatch path.
///
/// The call protocol is one of two shapes, and an implementation may rely on
/// that:
///
/// - **Named fields.** [`begin`](BodyEmitter::begin), then per declared field a
///   [`field`](BodyEmitter::field) naming it followed by exactly one of
///   [`literal`](BodyEmitter::literal), [`wire`](BodyEmitter::wire),
///   [`unsigned`](BodyEmitter::unsigned), [`prompt`](BodyEmitter::prompt), or
///   [`array`](BodyEmitter::array); then [`overrides`](BodyEmitter::overrides);
///   then [`finish`](BodyEmitter::finish).
/// - **Whole body.** [`whole`](BodyEmitter::whole) alone, then
///   [`finish`](BodyEmitter::finish). No `begin`, no fields.
pub trait BodyEmitter {
    /// What this emitter produces — request bytes, a decoded value, protobuf
    /// message parts, multipart form parts.
    type Output;

    /// Start a named-field body. Called once, before any field.
    fn begin(&mut self, size: SizeHint) -> Result<()>;

    /// Open the field `name`; exactly one value call follows.
    fn field(&mut self, name: &str) -> Result<()>;

    /// An endpoint-generated value bound to the open field. Both forms are
    /// offered because they cost different things to different emitters: a JSON
    /// emitter splices [`LiteralValue::wire`] verbatim, while an emitter
    /// building a structured value clones [`LiteralValue::value`] and parses
    /// nothing.
    fn literal(&mut self, literal: &LiteralValue) -> Result<()>;

    /// Write one small per-turn unsigned value without changing field order.
    fn unsigned(&mut self, value: u32) -> Result<()> {
        self.literal(&LiteralValue::new(Value::from(value)))
    }

    /// One complete pre-serialized JSON value occupying the open field.
    fn wire(&mut self, wire: &Bytes) -> Result<()>;

    /// An ordered array of pre-serialized object wires occupying the open
    /// field. The iterator resolves store handles lazily, so a handle-addressed
    /// plan never materializes an intermediate `Vec<Bytes>`, and it borrows
    /// inline wires rather than bumping a refcount per message per dispatch.
    fn array<'wire>(
        &mut self,
        elements: &mut dyn Iterator<Item = Result<Cow<'wire, Bytes>>>,
    ) -> Result<()>;

    /// Evaluate a compiled prompt in the envelope's reserved array field.
    /// Structure-consuming emitters retain their existing complete-value seam.
    fn prompt(&mut self, program: &mut ProgramEmission<'_>) -> Result<()> {
        self.wire(&program.materialize()?)
    }

    /// A complete authored object occupying the whole body
    /// ([`BodyPlan::Raw`], [`BodyPlan::Prebuilt`]).
    ///
    /// `overrides` is passed here rather than folded into
    /// [`overrides`](BodyEmitter::overrides) because raw override semantics —
    /// always-append tail, authored whitespace preserved, a duplicate key
    /// permitted — are not the in-place-or-append semantics of a named-field
    /// program. Collapsing the two rewrites authored bytes.
    fn whole(&mut self, wire: &Bytes, overrides: &Overrides) -> Result<()>;

    /// Per-dispatch top-level fields, appended after the program's own fields.
    ///
    /// `inner_wire` is `overrides.inner_bytes()` serialized once by the driver
    /// (the driver needs its length for the [`SizeHint`] regardless): the
    /// enclosing braces are stripped, so it splices directly into an open
    /// object. A JSON emitter appends it; an emitter that builds a structured
    /// value reads `overrides.fields()` and ignores it.
    fn overrides(&mut self, overrides: &Overrides, inner_wire: &[u8]) -> Result<()>;

    /// Complete the body.
    fn finish(self) -> Result<Self::Output>;
}

/// Play `plan` into `emitter`, resolving segment handles against `store` and
/// applying the per-dispatch `overrides`.
pub fn emit<E: BodyEmitter, S: SegmentStore + ?Sized>(
    plan: &BodyPlan,
    store: &S,
    overrides: &Overrides,
    emitter: E,
) -> Result<E::Output> {
    emit_body(
        plan,
        store,
        overrides,
        None,
        &RequestBindings::default(),
        emitter,
    )
}

/// Emit a reserved request envelope with a compiled prompt in place, without
/// filling its field with a temporary collection of message handles.
pub fn emit_program<E: BodyEmitter, S: SegmentStore + ?Sized>(
    plan: &BodyPlan,
    store: &S,
    overrides: &Overrides,
    program: &mut ProgramEmission<'_>,
    bindings: &RequestBindings,
    emitter: E,
) -> Result<E::Output> {
    emit_body(plan, store, overrides, Some(program), bindings, emitter)
}

fn emit_body<E: BodyEmitter, S: SegmentStore + ?Sized>(
    plan: &BodyPlan,
    store: &S,
    overrides: &Overrides,
    program_emission: Option<&mut ProgramEmission<'_>>,
    bindings: &RequestBindings,
    mut emitter: E,
) -> Result<E::Output> {
    if program_emission.is_some() && !matches!(plan, BodyPlan::Fields(_)) {
        return Err(SegmentError::ReservedField(
            "a whole-body plan has no reserved prompt field".into(),
        ));
    }
    match plan {
        BodyPlan::Raw(handle) => {
            let node = store.required_node(*handle)?;
            if node.kind() != ContentKind::Raw {
                return Err(SegmentError::PayloadKind {
                    handle: *handle,
                    expected: "raw",
                    actual: node.kind_name(),
                });
            }
            emitter.whole(&store.shared(store.view(*handle)?)?, overrides)?;
        }
        // Already a complete object; the emitter applies any (rare) override
        // tail and otherwise takes the prebuilt bytes without a store lookup.
        BodyPlan::Prebuilt(bytes) => emitter.whole(bytes, overrides)?,
        BodyPlan::Fields(program) => {
            emit_fields(
                program,
                store,
                overrides,
                program_emission,
                bindings,
                &mut emitter,
            )?;
        }
    }
    emitter.finish()
}

fn output_token_limit(bindings: &RequestBindings) -> Result<u32> {
    bindings
        .output_token_limit
        .ok_or_else(|| SegmentError::ReservedField("output token limit was not bound".into()))
}

fn program_envelope_len<S: SegmentStore + ?Sized>(
    fields: &[(FieldName, FieldValue)],
    store: &S,
    prompt_len: usize,
    bindings: &RequestBindings,
) -> Result<usize> {
    let overflow = || SegmentError::Validation("program envelope length overflow".into());
    let mut total = 2_usize;
    for (index, (name, value)) in fields.iter().enumerate() {
        let len = match value {
            FieldValue::Reserved => prompt_len,
            FieldValue::OutputTokenLimit => {
                let value = output_token_limit(bindings)?;
                if value == 0 {
                    1
                } else {
                    value.ilog10() as usize + 1
                }
            }
            FieldValue::Segment(handle) => segment_field_view(store, *handle)?.len(),
            FieldValue::Segments(handles) => {
                let mut len = 2_usize;
                for (index, handle) in handles.iter().enumerate() {
                    len = len
                        .checked_add(segment_field_view(store, *handle)?.len())
                        .and_then(|len| len.checked_add(usize::from(index != 0)))
                        .ok_or_else(overflow)?;
                }
                len
            }
            value => value_len(value).ok_or_else(|| {
                SegmentError::InvalidWire("program envelope literal has no compiled wire".into())
            })?,
        };
        total = total
            .checked_add(field_name_len(name))
            .and_then(|len| len.checked_add(1 + usize::from(index != 0)))
            .and_then(|total| total.checked_add(len))
            .ok_or_else(overflow)?;
    }
    Ok(total)
}

/// Play one named-field program, field by field.
fn emit_fields<E: BodyEmitter, S: SegmentStore + ?Sized>(
    program: &FieldProgram,
    store: &S,
    overrides: &Overrides,
    mut program_emission: Option<&mut ProgramEmission<'_>>,
    bindings: &RequestBindings,
    emitter: &mut E,
) -> Result<()> {
    let fields = program.fields();
    let prompt_len = match program_emission.as_deref_mut() {
        None => None,
        Some(prompt) => {
            if fields
                .iter()
                .filter(|(_, value)| matches!(value, FieldValue::Reserved))
                .count()
                != 1
            {
                return Err(SegmentError::ReservedField(
                    "a program envelope must have exactly one reserved prompt field".into(),
                ));
            }
            Some(prompt.array_len()?)
        }
    };
    let override_inner = overrides
        .inner_bytes()
        .map_err(|e| SegmentError::InvalidWire(e.to_string()))?;
    // The tail is per-dispatch, so the program's hint does not cover it.
    let tail = if override_inner.is_empty() {
        0
    } else {
        override_inner.len() + usize::from(!fields.is_empty())
    };
    // An exact hint makes the body one allocation with no slack; without one
    // (a store-dependent segment value) fall back to a rough guess.
    let size = match prompt_len {
        Some(prompt_len) => SizeHint::Exact(
            program_envelope_len(fields, store, prompt_len, bindings)?
                .checked_add(tail)
                .ok_or_else(|| {
                    SegmentError::Validation("program envelope length overflow".into())
                })?,
        ),
        None => match program.exact_len() {
            Some(exact) => SizeHint::Exact(exact + tail),
            None => SizeHint::Estimated(fields.len() * 32 + override_inner.len() + 2),
        },
    };
    emitter.begin(size)?;
    for (name, value) in fields {
        emitter.field(name)?;
        match value {
            FieldValue::Literal(literal) => emitter.literal(literal)?,
            FieldValue::OutputTokenLimit => emitter.unsigned(output_token_limit(bindings)?)?,
            FieldValue::Segment(handle) => emitter.wire(&segment_field_wire(store, *handle)?)?,
            FieldValue::Segments(handles) => {
                let mut elements = handles
                    .iter()
                    .map(|handle| message_wire(store, *handle).map(Cow::Owned));
                emitter.array(&mut elements)?;
            }
            FieldValue::Wires(wires) => {
                let mut elements = wires.iter().map(|wire| Ok(Cow::Borrowed(wire)));
                emitter.array(&mut elements)?;
            }
            FieldValue::Wire(wire) => emitter.wire(wire)?,
            // Whatever the emitter has written so far is dropped with the
            // error, so an unfilled slot yields no body at all rather than a
            // body missing the field the endpoint meant to put here.
            FieldValue::Reserved => match program_emission.as_deref_mut() {
                Some(prompt) => emitter.prompt(prompt)?,
                None => {
                    return Err(SegmentError::ReservedField(format!(
                        "field {name:?} was reserved but never filled; the endpoint must \
                         call fill_reserved before the body is materialized"
                    )));
                }
            },
        }
    }
    emitter.overrides(overrides, &override_inner)
}

/// The JSON [`BodyEmitter`]: concatenates literal bytes, pre-serialized segment
/// bytes, and message wires into the one contiguous request body, then appends
/// the small per-dispatch override tail. Content is never re-serialized.
#[derive(Debug, Default)]
pub struct JsonEmitter {
    buf: BytesMut,
    /// Set by [`BodyEmitter::whole`] instead of `buf`, so a whole-body plan with
    /// no overrides hands back the authored bytes as a refcount clone rather
    /// than copying them through the buffer. Mutually exclusive with the
    /// named-field path by the call protocol.
    whole: Option<Bytes>,
    /// The exact finished length when the program knew it, checked against the
    /// buffer before it is frozen.
    expected: Option<usize>,
    fields_written: usize,
}

struct PromptArraySink<'a> {
    store: &'a dyn SegmentStore,
    bytes: &'a mut BytesMut,
    messages: usize,
    error: Option<SegmentError>,
}

impl BodySink for PromptArraySink<'_> {
    fn message(&mut self) {
        if self.messages != 0 {
            self.bytes.put_u8(b',');
        }
        self.messages += 1;
    }

    fn view(&mut self, view: ByteView) {
        match view.bytes(self.store) {
            Ok(bytes) => self.bytes.put_slice(bytes),
            Err(error) => {
                self.error.get_or_insert(error);
            }
        }
    }

    fn owned(&mut self, bytes: &Bytes) {
        self.bytes.put_slice(bytes);
    }
    fn inline(&mut self, bytes: &[u8]) {
        self.bytes.put_slice(bytes);
    }
}

impl BodyEmitter for JsonEmitter {
    type Output = Bytes;

    fn begin(&mut self, size: SizeHint) -> Result<()> {
        self.buf = BytesMut::with_capacity(size.capacity());
        self.expected = size.exact();
        self.buf.put_u8(b'{');
        Ok(())
    }

    fn field(&mut self, name: &str) -> Result<()> {
        if self.fields_written > 0 {
            self.buf.put_u8(b',');
        }
        self.fields_written += 1;
        if name
            .bytes()
            .all(|byte| byte >= 0x20 && byte != b'"' && byte != b'\\')
        {
            self.buf.put_u8(b'"');
            self.buf.put_slice(name.as_bytes());
            self.buf.put_u8(b'"');
        } else {
            serde_json::to_writer((&mut self.buf).writer(), name)
                .map_err(|error| SegmentError::InvalidWire(error.to_string()))?;
        }
        self.buf.put_u8(b':');
        Ok(())
    }

    fn literal(&mut self, literal: &LiteralValue) -> Result<()> {
        // Spliced from the wire bound with the value; the fallback re-trials
        // the serialization that failed at bind time so the error surfaces here.
        match literal.wire() {
            Some(wire) => self.buf.put_slice(wire),
            None => serde_json::to_writer((&mut self.buf).writer(), literal.value())
                .map_err(|e| SegmentError::InvalidWire(e.to_string()))?,
        }
        Ok(())
    }

    fn unsigned(&mut self, value: u32) -> Result<()> {
        serde_json::to_writer((&mut self.buf).writer(), &value)
            .map_err(|error| SegmentError::InvalidWire(error.to_string()))
    }

    fn wire(&mut self, wire: &Bytes) -> Result<()> {
        self.buf.put_slice(wire);
        Ok(())
    }

    fn array<'wire>(
        &mut self,
        elements: &mut dyn Iterator<Item = Result<Cow<'wire, Bytes>>>,
    ) -> Result<()> {
        self.buf.put_u8(b'[');
        for (index, element) in elements.enumerate() {
            if index > 0 {
                self.buf.put_u8(b',');
            }
            let wire = element?;
            validate_object_slice(&wire).map_err(|error| {
                SegmentError::InvalidWire(format!("message at index {index}: {error}"))
            })?;
            self.buf.put_slice(&wire);
        }
        self.buf.put_u8(b']');
        Ok(())
    }

    fn prompt(&mut self, program: &mut ProgramEmission<'_>) -> Result<()> {
        self.buf.put_u8(b'[');
        // Borrow the store separately from the cursor's mutable evaluation.
        let store = program.store();
        let mut sink = PromptArraySink {
            store,
            bytes: &mut self.buf,
            messages: 0,
            error: None,
        };
        program.emit(&mut sink)?;
        if let Some(error) = sink.error {
            return Err(error);
        }
        self.buf.put_u8(b']');
        Ok(())
    }

    fn whole(&mut self, wire: &Bytes, overrides: &Overrides) -> Result<()> {
        // `finish` prefers the whole body over the buffer, so a driver that
        // mixed the two shapes would ship the authored object and silently drop
        // every field it emitted. Nothing about the resulting body looks wrong.
        debug_assert_eq!(
            self.fields_written, 0,
            "whole-body and named-field emission were mixed; the fields are being discarded"
        );
        self.whole = Some(splice_raw_object(wire, overrides)?);
        Ok(())
    }

    fn overrides(&mut self, _overrides: &Overrides, inner_wire: &[u8]) -> Result<()> {
        if !inner_wire.is_empty() {
            if self.fields_written > 0 {
                self.buf.put_u8(b',');
            }
            self.buf.put_slice(inner_wire);
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Bytes> {
        if let Some(whole) = self.whole {
            return Ok(whole);
        }
        self.buf.put_u8(b'}');
        if let Some(expected) = self.expected {
            debug_assert_eq!(
                expected,
                self.buf.len(),
                "exact_len drifted; a mutator failed to update it"
            );
        }
        Ok(self.buf.freeze())
    }
}

/// The shared JSON splicer: `BodyPlan` + dispatch [`Overrides`] → one `Bytes`.
///
/// A thin driver over [`JsonEmitter`], retained as the name every materializing
/// caller already uses.
pub struct JsonBodyMaterializer;

impl JsonBodyMaterializer {
    /// Materialize a plan against a store into the single request body buffer.
    pub fn materialize<S: SegmentStore + ?Sized>(
        plan: &BodyPlan,
        store: &S,
        overrides: &Overrides,
    ) -> Result<Bytes> {
        emit(plan, store, overrides, JsonEmitter::default())
    }
}

/// Resolve one non-array content segment to its exact wire bytes. Message,
/// raw, and token-ID segments carry a complete pre-serialized JSON value; text
/// and media segments are not spliceable as a JSON field here and are a
/// construction error.
fn segment_field_view<S: SegmentStore + ?Sized>(store: &S, handle: Handle) -> Result<ByteView> {
    let node = store.required_node(handle)?;
    if !matches!(
        node.kind(),
        ContentKind::Message | ContentKind::Raw | ContentKind::TokenIds
    ) {
        return Err(SegmentError::PayloadKind {
            handle,
            expected: "message-raw-or-token-ids",
            actual: node.kind_name(),
        });
    }
    let view = store.view(handle)?;
    store.bytes(view)?;
    Ok(view)
}

fn segment_field_wire<S: SegmentStore + ?Sized>(store: &S, handle: Handle) -> Result<Bytes> {
    store.shared(segment_field_view(store, handle)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::endpoint::PreparedWsMessage;
    use crate::model::exchange::endpoint::PreparedWsMessageRole;
    use crate::segment_store::layered::LayeredSegmentBuilder;
    use crate::segment_store::layered::LayeredSegmentStore;
    use crate::segment_store::materialize::build_message_body_from_wires;
    use crate::segment_store::segment::MediaKind;

    fn message(pool: &mut LayeredSegmentBuilder, wire: &'static [u8]) -> Handle {
        pool.intern_message("user", Bytes::from_static(wire), vec![1_u32])
            .unwrap()
    }

    #[test]
    fn messages_plan_is_byte_identical_to_message_splice() {
        let mut pool = LayeredSegmentBuilder::new();
        let system = message(&mut pool, br#"{"role":"system","content":"S"}"#);
        let user = message(&mut pool, br#"{"content":"hi","role":"user","x":1}"#);
        let mut overrides = Overrides::new();
        overrides.set_model("m");
        overrides.set_stream(true);
        let store = pool.freeze().unwrap();

        let plan = BodyPlan::new().array("messages", [system, user]);
        let planned = JsonBodyMaterializer::materialize(&plan, &store, &overrides).unwrap();

        let wires = [
            message_wire(&store, system).unwrap(),
            message_wire(&store, user).unwrap(),
        ];
        let spliced = build_message_body_from_wires(&wires, &overrides).unwrap();

        assert_eq!(planned, spliced);
        assert_eq!(
            planned,
            Bytes::from_static(
                br#"{"messages":[{"role":"system","content":"S"},{"content":"hi","role":"user","x":1}],"model":"m","stream":true}"#
            )
        );
    }

    #[test]
    fn num_choices_matches_the_payload_extractor_and_abstains_when_unreadable() {
        // Absent `n` is one, exactly as `extract_inputs` defaults it.
        assert_eq!(BodyPlan::new().str("model", "m").num_choices(), Some(1));
        assert_eq!(BodyPlan::new().int("n", 3).num_choices(), Some(3));
        // A non-positive or non-integer `n` is one in the extractor.
        assert_eq!(BodyPlan::new().int("n", 1).num_choices(), Some(1));
        assert_eq!(BodyPlan::new().int("n", 0).num_choices(), Some(1));
        assert_eq!(
            BodyPlan::new().str("n", "3").num_choices(),
            Some(1),
            "a string `n` is not an integer, so the extractor defaults to one"
        );
        // A `n` whose value is not a readable literal cannot be established
        // without decoding the serialized body.
        assert_eq!(
            BodyPlan::new()
                .wire_field("n", Bytes::from_static(b"3"))
                .num_choices(),
            None
        );
        // A duplicate `n` follows `serde_json`'s last-wins rule, so this reader
        // and the serialized body agree even though the builders append.
        assert_eq!(
            BodyPlan::new().int("n", 3).int("n", 5).num_choices(),
            Some(5)
        );
        // A last `n` that is not a readable literal still abstains rather than
        // falling back to an earlier duplicate.
        assert_eq!(
            BodyPlan::new()
                .int("n", 3)
                .wire_field("n", Bytes::from_static(b"5"))
                .num_choices(),
            None
        );
        for (prompt, expected) in [
            (serde_json::json!("one"), 3),
            (serde_json::json!(["one", "two"]), 6),
            (serde_json::json!([[1, 2], [3], []]), 9),
            (serde_json::json!(["one", [1, 2]]), 6),
            (serde_json::json!([1, 2, 3]), 3),
            (serde_json::json!([]), 3),
            (serde_json::json!(["one", null]), 3),
        ] {
            assert_eq!(
                BodyPlan::new()
                    .int("n", 3)
                    .literal("prompt", prompt)
                    .num_choices(),
                Some(expected)
            );
        }
        assert_eq!(
            BodyPlan::new()
                .int("n", 3)
                .wire_field("prompt", Bytes::from_static(br#"["one","two"]"#))
                .num_choices(),
            None,
            "a non-literal prompt falls back to decoding the sent body"
        );
        assert_eq!(
            BodyPlan::new()
                .literal("prompt", serde_json::json!(["one", "two"]))
                .literal("prompt", serde_json::json!([1, 2]))
                .num_choices(),
            Some(1),
            "the last duplicate prompt follows JSON last-wins semantics"
        );
        // A whole-body plan carries no field structure at all.
        assert_eq!(
            BodyPlan::Prebuilt(Bytes::from_static(b"{}")).num_choices(),
            None
        );
    }

    #[test]
    fn prebuilt_if_static_collapses_static_body_byte_identically() {
        // An image-retrieval-shaped body: one wire array, no per-dispatch tail.
        let images = [
            Bytes::from_static(br#"{"type":"image_url","url":"data:image/png;base64,AA=="}"#),
            Bytes::from_static(br#"{"type":"image_url","url":"data:image/png;base64,BB=="}"#),
        ];
        let plan = BodyPlan::new().wire_array("input", images);
        let baseline = plan.materialize_standalone().unwrap();

        // Non-streaming + no model/stream/max_tokens literal => collapses.
        let collapsed = plan.prebuilt_if_static(false);
        assert!(matches!(collapsed, BodyPlan::Prebuilt(_)));
        // Dispatch (empty overrides) yields byte-identical bytes, now via clone.
        assert_eq!(collapsed.materialize_standalone().unwrap(), baseline);
    }

    #[test]
    fn prebuilt_if_static_leaves_per_dispatch_and_streaming_bodies_alone() {
        // A chat-shaped body carrying a `model` literal must NOT collapse: the
        // effective-request path rewrites it per dispatch.
        let with_model = BodyPlan::new()
            .wire_array(
                "messages",
                [Bytes::from_static(br#"{"role":"user","content":"hi"}"#)],
            )
            .literal("model", Value::String("m".into()));
        assert!(matches!(
            with_model.prebuilt_if_static(false),
            BodyPlan::Fields(_)
        ));

        // A streaming-capable endpoint may toggle `stream` per dispatch, so even a
        // literal-free body stays a live plan.
        let streamable = BodyPlan::new().wire_array(
            "input",
            [Bytes::from_static(br#"{"type":"image_url","url":"x"}"#)],
        );
        assert!(matches!(
            streamable.prebuilt_if_static(true),
            BodyPlan::Fields(_)
        ));
    }

    #[test]
    fn wire_array_splices_identically_to_stored_segments() {
        let mut pool = LayeredSegmentBuilder::new();
        let a = message(&mut pool, br#"{"role":"user","content":"one"}"#);
        let b = message(&mut pool, br#"{"role":"assistant","content":"two"}"#);
        let store = pool.freeze().unwrap();
        let mut overrides = Overrides::new();
        overrides.set_model("m");

        let wire_a = message_wire(&store, a).unwrap();
        let wire_b = message_wire(&store, b).unwrap();

        let segment_plan = BodyPlan::new().array("messages", [a, b]);
        let wire_plan = BodyPlan::new().wire_array("messages", [wire_a.clone(), wire_b.clone()]);

        let from_segments =
            JsonBodyMaterializer::materialize(&segment_plan, &store, &overrides).unwrap();
        let from_wires = JsonBodyMaterializer::materialize(&wire_plan, &store, &overrides).unwrap();
        let spliced = build_message_body_from_wires(&[wire_a, wire_b], &overrides).unwrap();

        assert_eq!(from_wires, from_segments);
        assert_eq!(from_wires, spliced);
    }

    #[test]
    fn merged_object_bridge_is_byte_identical_to_to_vec() {
        // Covers messages-array splicing plus scalar, nested-object, string-array,
        // and user extra keys — every top-level shape a formatter emits.
        let object = serde_json::json!({
            "messages": [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "hi"}
            ],
            "model": "m",
            "stream": true,
            "max_completion_tokens": 8,
            "stream_options": {"include_usage": true},
            "input": ["a", "b"],
            "user_extra_key": {"nested": [1, 2, 3]}
        });
        let map = object.as_object().unwrap();
        let bridged = BodyPlan::from_object(map)
            .unwrap()
            .materialize_standalone()
            .unwrap();
        assert_eq!(bridged, Bytes::from(serde_json::to_vec(&object).unwrap()));
    }

    #[test]
    fn plan_merge_overrides_matches_object_insert_then_to_vec() {
        let object = serde_json::json!({
            "messages": [{"role": "user", "content": "q"}],
            "model": "old",
            "stream": true
        });
        let mut overrides = Overrides::new();
        overrides.set_model("new"); // existing key -> in-place
        overrides.set_stream(false); // existing key -> in-place
        overrides.insert("seed", Value::from(7)); // new key -> append

        let mut merged = object.as_object().unwrap().clone();
        for (key, value) in overrides.fields() {
            merged.insert(key.clone(), value.clone());
        }
        let merged_bytes = Bytes::from(serde_json::to_vec(&Value::Object(merged)).unwrap());

        let mut plan = BodyPlan::from_object(object.as_object().unwrap()).unwrap();
        plan.merge_overrides(&overrides);
        assert_eq!(plan.materialize_standalone().unwrap(), merged_bytes);
    }

    #[test]
    fn raw_plan_reproduces_raw_payload_fast_path() {
        let mut pool = LayeredSegmentBuilder::new();
        let authored = Bytes::from_static(b" \t{\"z\":1, \"messages\":[]}\n");
        let raw = pool.intern_raw(authored.clone()).unwrap();
        let store = pool.freeze().unwrap();

        let plan = BodyPlan::raw(raw);
        assert_eq!(
            JsonBodyMaterializer::materialize(&plan, &store, &Overrides::new()).unwrap(),
            authored
        );

        let mut overrides = Overrides::new();
        overrides.set_model("new");
        assert_eq!(
            JsonBodyMaterializer::materialize(&plan, &store, &overrides).unwrap(),
            Bytes::from_static(b" \t{\"z\":1, \"messages\":[],\"model\":\"new\"}\n")
        );
    }

    #[test]
    fn mixed_literal_segment_and_array_fields_concatenate_in_order() {
        let mut pool = LayeredSegmentBuilder::new();
        let msg = message(&mut pool, br#"{"role":"user","content":"hi"}"#);
        let tools = pool
            .intern_raw(Bytes::from_static(br#"[{"type":"function"}]"#))
            .unwrap();
        let store = pool.freeze().unwrap();

        let plan = BodyPlan::new()
            .str("model", "gpt")
            .array("messages", [msg])
            .segment("tools", tools)
            .int("max_tokens", 7)
            .bool("stream", false);
        let body = JsonBodyMaterializer::materialize(&plan, &store, &Overrides::new()).unwrap();

        assert_eq!(
            body,
            Bytes::from_static(
                br#"{"model":"gpt","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function"}],"max_tokens":7,"stream":false}"#
            )
        );
        // Must be valid JSON with the expected field values.
        let decoded: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(decoded["model"], "gpt");
        assert_eq!(decoded["max_tokens"], 7);
        assert_eq!(decoded["messages"][0]["content"], "hi");
    }

    #[test]
    fn opt_segment_omits_absent_fields() {
        let mut pool = LayeredSegmentBuilder::new();
        let msg = message(&mut pool, br#"{"role":"user","content":"q"}"#);
        let store = pool.freeze().unwrap();
        let plan = BodyPlan::new()
            .array("messages", [msg])
            .opt_segment("tools", None);
        let body = JsonBodyMaterializer::materialize(&plan, &store, &Overrides::new()).unwrap();
        assert_eq!(
            body,
            Bytes::from_static(br#"{"messages":[{"role":"user","content":"q"}]}"#)
        );
    }

    fn hint(plan: &BodyPlan) -> Option<usize> {
        match plan {
            BodyPlan::Fields(program) => program.exact_len(),
            BodyPlan::Raw(_) | BodyPlan::Prebuilt(_) => None,
        }
    }

    #[test]
    fn authored_field_names_cannot_inject_object_members() {
        let injected_name = "safe\":0,\"model";
        let plan = BodyPlan::new().str(injected_name, "attacker");
        let wire = plan.materialize_standalone().unwrap();
        assert_eq!(hint(&plan), Some(wire.len()));
        let decoded: Value = serde_json::from_slice(&wire).unwrap();
        assert_eq!(decoded, serde_json::json!({injected_name: "attacker"}));
        assert!(decoded.get("model").is_none());
    }

    #[test]
    fn exact_lengths_and_field_names_match_json_for_every_escape() {
        for name in (0_u8..=127)
            .map(|byte| format!("before{}after", char::from(byte)))
            .chain([String::new(), "中文/é/😀/\u{2028}".into()])
        {
            let mut object = serde_json::Map::new();
            object.insert(name.clone(), Value::from(42));
            let plan = BodyPlan::from_object(&object).unwrap();
            let wire = plan.materialize_standalone().unwrap();
            assert_eq!(hint(&plan), Some(wire.len()), "{name:?}");
            assert_eq!(
                wire.as_ref(),
                serde_json::to_vec(&object).unwrap(),
                "{name:?}"
            );
        }
    }

    #[test]
    fn exact_len_matches_materialized_length() {
        // Literals only, covering escaping and number formatting.
        let literals = BodyPlan::new()
            .str("model", "a \"quoted\" \u{2028} model")
            .int("max_tokens", 1024)
            .bool("stream", false)
            .literal("stream_options", serde_json::json!({"include_usage": true}));
        assert_eq!(
            hint(&literals),
            Some(literals.materialize_standalone().unwrap().len())
        );

        // Literals plus a spliced wire array.
        let with_wires = BodyPlan::new()
            .wire_array(
                "messages",
                [
                    Bytes::from_static(br#"{"role":"system","content":"S"}"#),
                    Bytes::from_static(br#"{"role":"user","content":"hi"}"#),
                ],
            )
            .str("model", "m")
            .bool("stream", true);
        assert_eq!(
            hint(&with_wires),
            Some(with_wires.materialize_standalone().unwrap().len())
        );

        // A folded-in override tail: in-place replacement and append together.
        let mut overrides = Overrides::new();
        overrides.set_model("a-much-longer-model-name");
        overrides.set_stream(false);
        overrides.insert("seed", Value::from(7));
        let mut merged = with_wires.clone();
        merged.merge_overrides(&overrides);
        assert_eq!(
            hint(&merged),
            Some(merged.materialize_standalone().unwrap().len())
        );

        // The hint excludes the per-dispatch tail, so a dispatch carrying an
        // unmerged override set materializes to more than the program's length.
        let dispatched = JsonBodyMaterializer::materialize(
            &with_wires,
            &LayeredSegmentStore::default(),
            &overrides,
        )
        .unwrap();
        assert!(hint(&with_wires).unwrap() < dispatched.len());
    }

    #[test]
    fn literal_wire_is_bound_once_and_matches_the_serializer() {
        // The wire is spliced verbatim at materialization, so it must be exactly
        // what `to_writer` would have emitted — escaping, float and large-integer
        // formatting included.
        for value in [
            Value::String("esc \"q\" \\ \n \u{2028} \u{1f600}".into()),
            Value::from(1.0e-7_f64),
            Value::from(u64::MAX),
            serde_json::json!({"include_usage": true, "nested": [1, 2, 3]}),
            serde_json::json!((0..4096).collect::<Vec<u32>>()),
        ] {
            let literal = LiteralValue::new(value.clone());
            assert_eq!(
                literal.wire().map(|wire| wire.as_ref()),
                Some(serde_json::to_vec(&value).unwrap().as_slice()),
                "cached literal wire drifted from the serializer"
            );
        }

        // And the spliced body matches a whole-object serialization.
        let object = serde_json::json!({
            "token_ids": (0..2048).collect::<Vec<u32>>(),
            "sampling_params": {"max_tokens": 16},
            "stream": false
        });
        let plan = BodyPlan::from_object(object.as_object().unwrap()).unwrap();
        assert_eq!(
            plan.materialize_standalone().unwrap(),
            Bytes::from(serde_json::to_vec(&object).unwrap())
        );
    }

    #[test]
    fn literal_wire_retains_no_capacity_slack() {
        // `serde_json::to_vec` hands back a 128-byte-minimum, doubling-grown Vec.
        // Handing that to `Bytes::from` directly would retain the slack for the
        // life of a cached plan and allocate a `Shared` eagerly; right-sizing
        // first takes the promotable path. `BytesMut::from` reclaims a unique
        // buffer without copying, so its capacity reports what was retained.
        for value in [
            Value::Bool(false),
            Value::String("m".into()),
            serde_json::json!((0..4096).collect::<Vec<u32>>()),
        ] {
            let expected = serde_json::to_vec(&value).unwrap().len();
            let wire = LiteralValue::new(value)
                .wire()
                .cloned()
                .expect("value serializes");
            assert_eq!(wire.len(), expected);
            assert_eq!(
                BytesMut::from(wire).capacity(),
                expected,
                "literal wire retained capacity slack; \
                 was `Bytes::from(Vec)` restored in place of the boxed slice?"
            );
        }

        // The probe must be able to see slack, or the assertions above are
        // vacuous: the un-right-sized shape has to report the Vec's capacity.
        let slack = serde_json::to_vec(&Value::Bool(false)).unwrap();
        let retained = slack.capacity();
        assert!(retained > slack.len(), "to_vec does not over-allocate");
        assert_eq!(BytesMut::from(Bytes::from(slack)).capacity(), retained);
    }

    #[test]
    fn exact_len_is_absent_for_store_dependent_values() {
        let mut pool = LayeredSegmentBuilder::new();
        let msg = message(&mut pool, br#"{"role":"user","content":"hi"}"#);
        let store = pool.freeze().unwrap();

        let mut plan = BodyPlan::new().array("messages", [msg]).str("model", "m");
        assert_eq!(hint(&plan), None);
        // Materialization still succeeds on the fallback capacity path.
        assert!(JsonBodyMaterializer::materialize(&plan, &store, &Overrides::new()).is_ok());

        // Replacing the segment array with wires makes the length knowable again.
        let BodyPlan::Fields(program) = &mut plan else {
            panic!("field plan");
        };
        let index = program.position("messages").unwrap();
        program.replace_at(
            index,
            FieldValue::Wires(smallvec::smallvec![Bytes::from_static(
                br#"{"role":"user","content":"hi"}"#
            )]),
        );
        assert_eq!(
            hint(&plan),
            Some(plan.materialize_standalone().unwrap().len())
        );
    }

    /// The payload key a dialect inserts purely to hold a field's position.
    fn reserving_payload() -> serde_json::Map<String, Value> {
        let mut payload = serde_json::Map::new();
        payload.insert("messages".into(), Value::Null);
        payload.insert("model".into(), Value::String("m".into()));
        payload
    }

    fn wires(count: usize) -> SmallVec<[Bytes; 1]> {
        (0..count)
            .map(|_| Bytes::from_static(br#"{"role":"user","content":"hi"}"#))
            .collect()
    }

    #[test]
    fn unfilled_reserved_field_is_an_error_not_an_empty_array() {
        let plan = BodyPlan::from_object_reserving(&reserving_payload(), &["messages"]).unwrap();
        assert!(
            plan.materialize_standalone().is_err(),
            "an unfilled Reserved field must fail loudly, not emit []"
        );
        // And it must not be paying for a capacity hint it cannot honor.
        assert_eq!(hint(&plan), None);
    }

    #[test]
    fn filling_an_absent_field_is_an_error() {
        let mut plan = BodyPlan::from_object_reserving(&serde_json::Map::new(), &[]).unwrap();
        assert!(
            plan.fill_reserved("messages", wires(1)).is_err(),
            "filling a field the plan does not declare must error"
        );

        // Reserving a name the payload never declared fails at construction —
        // the failure mode of a dialect that forgot or misspelled its marker.
        assert!(BodyPlan::from_object_reserving(&reserving_payload(), &["mesages"]).is_err()); // codespell:ignore

        // A declared-but-not-reserved field is not a fill target either: that is
        // a dialect that dropped the reservation but kept the fill.
        let mut unreserved = BodyPlan::from_object_reserving(&reserving_payload(), &[]).unwrap();
        assert!(unreserved.fill_reserved("messages", wires(1)).is_err());

        // Nor is a slot that was already filled.
        let mut filled =
            BodyPlan::from_object_reserving(&reserving_payload(), &["messages"]).unwrap();
        filled.fill_reserved("messages", wires(1)).unwrap();
        assert!(filled.fill_reserved("messages", wires(1)).is_err());
    }

    #[test]
    fn empty_fill_still_dispatches_an_empty_array_rather_than_failing_the_run() {
        // Data-dependent, unlike a missing reservation: a Responses turn whose
        // recorded output is entirely replay-unsafe lowers to zero wires. The `[]`
        // placeholder ships and the server rejects that one request while the
        // run continues; erroring here would instead `?` out of
        // `Workload::execute` and kill the phase, so one bad conversation in a
        // healthy dataset would take the whole benchmark down.
        let mut plan =
            BodyPlan::from_object_reserving(&reserving_payload(), &["messages"]).unwrap();
        plan.fill_reserved("messages", SmallVec::new()).unwrap();
        assert_eq!(
            plan.materialize_standalone().unwrap(),
            Bytes::from_static(br#"{"messages":[],"model":"m"}"#),
            "an empty fill must stay byte-identical to the placeholder it replaced"
        );
    }

    #[test]
    fn filled_reservation_is_byte_identical_to_the_placeholder_splice() {
        // The reserved slot must hold the field's ordinal position exactly: a
        // slot that drifted to the end would still be valid JSON and still
        // carry every message, so only the bytes catch it.
        let message = br#"{"role":"user","content":"hi"}"#;
        let expected = Bytes::from_static(
            br#"{"messages":[{"role":"user","content":"hi"}],"model":"m","stream":true}"#,
        );

        let mut payload = serde_json::Map::new();
        payload.insert("messages".into(), Value::Null);
        payload.insert("model".into(), Value::String("m".into()));
        payload.insert("stream".into(), Value::Bool(true));
        let mut plan = BodyPlan::from_object_reserving(&payload, &["messages"]).unwrap();
        plan.fill_reserved("messages", smallvec::smallvec![Bytes::from_static(message)])
            .unwrap();

        let body = plan.materialize_standalone().unwrap();
        assert_eq!(body, expected);
        // Filling restores an exact hint: the slot's length became knowable.
        assert_eq!(hint(&plan), Some(body.len()));
    }

    #[test]
    fn token_ids_segments_are_spliceable_as_pre_serialized_json_wire() {
        let mut pool = LayeredSegmentBuilder::new();
        let tokens = pool.intern_token_ids([1_u32, 2]).unwrap();
        let store = pool.freeze().unwrap();
        let plan = BodyPlan::new().segment("field", tokens);
        let body = JsonBodyMaterializer::materialize(&plan, &store, &Overrides::new()).unwrap();
        assert_eq!(&body[..], br#"{"field":[1,2]}"#);
    }

    #[test]
    fn text_and_media_segments_are_still_rejected() {
        let mut pool = LayeredSegmentBuilder::new();
        let text = pool
            .intern_text("user", Bytes::from_static(b"hello"), 1)
            .unwrap();
        let media = pool
            .intern_media(MediaKind::Image, Bytes::from_static(b"\x89PNG"))
            .unwrap();
        let store = pool.freeze().unwrap();
        for (kind, handle) in [("text", text), ("media", media)] {
            let plan = BodyPlan::new().segment("field", handle);
            let error = JsonBodyMaterializer::materialize(&plan, &store, &Overrides::new())
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("expected message-raw-or-token-ids"),
                "{kind}: {error}"
            );
        }
    }

    /// Reference materializer, frozen verbatim as the other side of the
    /// byte-identity differential below.
    ///
    /// Do not evolve this to track new behavior: a divergence from it is
    /// precisely what the differential exists to report. A new
    /// [`FieldValue`] variant makes its `match` non-exhaustive, which is the
    /// intended prompt to decide deliberately what the reference should say.
    fn reference_materialize<S: SegmentStore + ?Sized>(
        plan: &BodyPlan,
        store: &S,
        overrides: &Overrides,
    ) -> Result<Bytes> {
        let program = match plan {
            BodyPlan::Raw(handle) => {
                return match store.required_node(*handle)?.kind() {
                    ContentKind::Raw => {
                        splice_raw_object(&store.shared(store.view(*handle)?)?, overrides)
                    }
                    _ => Err(SegmentError::PayloadKind {
                        handle: *handle,
                        expected: "raw",
                        actual: store.required_node(*handle)?.kind_name(),
                    }),
                };
            }
            BodyPlan::Prebuilt(bytes) => return splice_raw_object(bytes, overrides),
            BodyPlan::Fields(program) => program,
        };
        let fields = program.fields();
        let override_inner = overrides
            .inner_bytes()
            .map_err(|e| SegmentError::InvalidWire(e.to_string()))?;
        let tail = if override_inner.is_empty() {
            0
        } else {
            override_inner.len() + usize::from(!fields.is_empty())
        };
        let capacity = match program.exact_len() {
            Some(exact) => exact + tail,
            None => fields.len() * 32 + override_inner.len() + 2,
        };
        let mut body = BytesMut::with_capacity(capacity);
        body.put_u8(b'{');
        for (index, (name, value)) in fields.iter().enumerate() {
            if index > 0 {
                body.put_u8(b',');
            }
            body.put_u8(b'"');
            body.put_slice(name.as_bytes());
            body.put_slice(b"\":");
            match value {
                FieldValue::Literal(literal) => match literal.wire() {
                    Some(wire) => body.put_slice(wire),
                    None => serde_json::to_writer((&mut body).writer(), literal.value())
                        .map_err(|e| SegmentError::InvalidWire(e.to_string()))?,
                },
                FieldValue::Segment(handle) => body.put_slice(&segment_field_wire(store, *handle)?),
                FieldValue::Segments(handles) => {
                    body.put_u8(b'[');
                    for (element, handle) in handles.iter().enumerate() {
                        if element > 0 {
                            body.put_u8(b',');
                        }
                        let wire = message_wire(store, *handle)?;
                        reference_push_message(&mut body, &wire, element)?;
                    }
                    body.put_u8(b']');
                }
                FieldValue::Wires(wires) => {
                    body.put_u8(b'[');
                    for (element, wire) in wires.iter().enumerate() {
                        if element > 0 {
                            body.put_u8(b',');
                        }
                        reference_push_message(&mut body, wire, element)?;
                    }
                    body.put_u8(b']');
                }
                FieldValue::OutputTokenLimit => {
                    return Err(SegmentError::ReservedField(
                        "output token limit was not bound".into(),
                    ));
                }
                FieldValue::Reserved => {
                    return Err(SegmentError::ReservedField(format!(
                        "field {name:?} was reserved but never filled; the endpoint must \
                         call fill_reserved before the body is materialized"
                    )));
                }
                FieldValue::Wire(wire) => body.put_slice(wire),
            }
        }
        if !override_inner.is_empty() {
            if !fields.is_empty() {
                body.put_u8(b',');
            }
            body.put_slice(&override_inner);
        }
        body.put_u8(b'}');
        Ok(body.freeze())
    }

    fn reference_push_message(body: &mut BytesMut, wire: &[u8], index: usize) -> Result<()> {
        validate_object_slice(wire).map_err(|error| {
            SegmentError::InvalidWire(format!("message at index {index}: {error}"))
        })?;
        body.put_slice(wire);
        Ok(())
    }

    #[test]
    fn emitter_is_byte_identical_to_the_pre_emitter_materializer() {
        let mut pool = LayeredSegmentBuilder::new();
        let system = message(&mut pool, br#"{"role":"system","content":"S"}"#);
        let user = message(&mut pool, br#"{"content":"hi","role":"user","x":1}"#);
        let tools = pool
            .intern_raw(Bytes::from_static(br#"[{"type":"function"}]"#))
            .unwrap();
        let raw = pool
            .intern_raw(Bytes::from_static(b" \t{\"z\":1, \"messages\":[]}\n"))
            .unwrap();
        let tokens = pool.intern_token_ids([1_u32, 2]).unwrap();
        let store = pool.freeze().unwrap();

        let wire = |bytes: &'static [u8]| Bytes::from_static(bytes);
        let plans: Vec<(&str, BodyPlan)> = vec![
            ("empty", BodyPlan::new()),
            (
                "literals only",
                BodyPlan::new()
                    .str("model", "a \"quoted\" \u{2028} model")
                    .int("max_tokens", 1024)
                    .bool("stream", false)
                    .literal("stream_options", serde_json::json!({"include_usage": true})),
            ),
            (
                "wire array plus literals",
                BodyPlan::new()
                    .wire_array(
                        "messages",
                        [
                            wire(br#"{"role":"system","content":"S"}"#),
                            wire(br#"{"role":"user","content":"hi"}"#),
                        ],
                    )
                    .str("model", "m")
                    .bool("stream", true),
            ),
            (
                "empty wire array",
                BodyPlan::new().wire_array("messages", []).str("model", "m"),
            ),
            (
                "stored segments",
                BodyPlan::new()
                    .array("messages", [system, user])
                    .str("model", "m"),
            ),
            (
                "mixed segment, array, and literals",
                BodyPlan::new()
                    .str("model", "gpt")
                    .array("messages", [user])
                    .segment("tools", tools)
                    .int("max_tokens", 7)
                    .bool("stream", false),
            ),
            ("raw", BodyPlan::raw(raw)),
            (
                "prebuilt",
                BodyPlan::new()
                    .wire_array("input", [wire(br#"{"type":"image_url","url":"x"}"#)])
                    .prebuilt_if_static(false),
            ),
            (
                "unfilled reserved slot",
                BodyPlan::from_object_reserving(&reserving_payload(), &["messages"]).unwrap(),
            ),
            (
                "non-spliceable segment",
                BodyPlan::new().segment("f", tokens),
            ),
        ];

        let mut tail = Overrides::new();
        tail.set_model("a-much-longer-model-name");
        tail.set_stream(false);
        tail.insert("seed", Value::from(7));

        for (name, plan) in &plans {
            for (variant, overrides) in [("no overrides", &Overrides::new()), ("tail", &tail)] {
                let expected = reference_materialize(plan, &store, overrides);
                let actual = JsonBodyMaterializer::materialize(plan, &store, overrides);
                match (expected, actual) {
                    (Ok(expected), Ok(actual)) => assert_eq!(
                        actual, expected,
                        "emitter diverged from the reference for {name} / {variant}"
                    ),
                    (Err(_), Err(_)) => {}
                    (expected, actual) => panic!(
                        "emitter and reference disagreed on failure for {name} / {variant}: \
                         reference={expected:?} emitter={actual:?}"
                    ),
                }
            }
        }
    }

    #[test]
    fn raw_and_prebuilt_bodies_are_handed_over_without_copying() {
        // The whole-body plans exist to make dispatch a refcount bump; routing
        // them through the emitter's buffer would still be byte-identical, so
        // only pointer identity catches the regression.
        let authored = Bytes::from_static(br#"{"messages":[],"z":1}"#);
        let mut pool = LayeredSegmentBuilder::new();
        let raw = pool.intern_raw(authored.clone()).unwrap();
        let store = pool.freeze().unwrap();

        let from_raw =
            JsonBodyMaterializer::materialize(&BodyPlan::raw(raw), &store, &Overrides::new())
                .unwrap();
        assert_eq!(from_raw.as_ref(), authored.as_ref());
        assert_eq!(
            from_raw.as_ptr(),
            store.bytes(store.view(raw).unwrap()).unwrap().as_ptr()
        );

        let prebuilt = BodyPlan::Prebuilt(authored.clone());
        let from_prebuilt =
            JsonBodyMaterializer::materialize(&prebuilt, &store, &Overrides::new()).unwrap();
        assert_eq!(from_prebuilt.as_ptr(), authored.as_ptr());
    }

    #[test]
    fn exact_hint_reserves_the_body_without_slack() {
        // The emitter's whole reason for taking a `SizeHint::Exact` is one
        // allocation with nothing retained; `BytesMut::from` reclaims the buffer
        // without copying, so its capacity reports what was retained.
        //
        // That reclaim happens **only while `ref_cnt == 1`**. A second live
        // handle — `BytesMut::from(body.clone())`, keeping `body` alive — sends
        // it down the non-unique branch instead, which copies into a fresh
        // right-sized `Vec` and reports `capacity() == len()` for any input.
        // The probe must own the sole handle, so measure the length first and
        // move the body in.
        let plan = BodyPlan::new()
            .wire_array(
                "messages",
                [Bytes::from_static(br#"{"role":"user","content":"hi"}"#)],
            )
            .str("model", "m")
            .bool("stream", true);
        let body = plan.materialize_standalone().unwrap();
        let len = body.len();
        assert_eq!(BytesMut::from(body).capacity(), len);

        // And the probe must be able to see slack, or the assertion above is
        // vacuous for a different reason: an over-reserved buffer of the same
        // shape has to report its retained capacity through this measurement.
        let mut over_reserved = BytesMut::with_capacity(4096);
        over_reserved.put_slice(br#"{"model":"m"}"#);
        let over_reserved = over_reserved.freeze();
        let over_reserved_len = over_reserved.len();
        assert!(
            BytesMut::from(over_reserved).capacity() > over_reserved_len,
            "the capacity probe cannot tell a right-sized buffer from an over-reserved one"
        );
    }

    #[test]
    fn a_handle_addressed_plan_is_refused_at_the_dispatch_boundary() {
        let mut pool = LayeredSegmentBuilder::default();
        let handle = message(&mut pool, br#"{"role":"user","content":"hi"}"#);

        // A `Raw` plan resolves its whole body through the store, and a `Fields`
        // program with a segment value resolves that field through it; neither
        // can materialize once the store is out of reach.
        assert!(RequestBody::planned(std::sync::Arc::new(BodyPlan::raw(handle))).is_err());
        assert!(
            RequestBody::planned(std::sync::Arc::new(
                BodyPlan::new().array("messages", [handle])
            ))
            .is_err()
        );
    }

    #[test]
    fn websocket_body_is_handle_free_and_not_http_wire() {
        let operation = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(br#"{"type":"response.create"}"#),
                PreparedWsMessageRole::MeasuredInput,
            )],
            Some(Bytes::from_static(br#"{"model":"test"}"#)),
        );
        let body = RequestBody::WebSocket(std::sync::Arc::new(operation));

        assert!(body.to_wire().is_err());
        let operation = body.websocket().unwrap();
        assert_eq!(operation.messages().len(), 1);
        assert_eq!(
            operation.http_sse_fallback_body(),
            Some(&Bytes::from_static(br#"{"model":"test"}"#))
        );
    }

    #[test]
    fn a_retained_plan_materializes_the_body_it_would_have_dispatched() {
        let plan = BodyPlan::new()
            .wire_array(
                "messages",
                [Bytes::from_static(br#"{"role":"user","content":"hi"}"#)],
            )
            .str("model", "m");
        let direct = plan.materialize_standalone().unwrap();

        let body = RequestBody::planned(std::sync::Arc::new(plan)).unwrap();
        assert_eq!(body.to_wire().unwrap(), direct);
        assert!(body.plan().is_some());

        // And the wire form hands the same bytes straight back.
        assert_eq!(RequestBody::wire(direct.clone()).to_wire().unwrap(), direct);
        assert!(RequestBody::wire(direct).plan().is_none());
    }

    #[test]
    fn consuming_the_body_yields_the_same_wire_bytes_as_borrowing_it() {
        let plan = BodyPlan::new()
            .wire_array(
                "messages",
                [Bytes::from_static(br#"{"role":"user","content":"hi"}"#)],
            )
            .str("model", "m");
        let bodies = [
            RequestBody::wire(Bytes::from_static(br#"{"model":"m"}"#)),
            RequestBody::planned(std::sync::Arc::new(plan)).unwrap(),
            RequestBody::Value(Box::new(serde_json::json!({"model": "m", "n": 1}))),
        ];
        for body in bodies {
            let borrowed = body.to_wire().unwrap();
            assert_eq!(body.into_wire().unwrap(), borrowed);
        }
    }
}
