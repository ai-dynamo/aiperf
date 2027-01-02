// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The store-free structured body program a transport plugin can materialize.
//!
//! The runtime's `BodyPlan` has two kinds of field value: those that carry their
//! own serialized wire, and those that carry an [`crate::model::exchange::endpoint::Handle`]
//! into the run's segment store. Only the first kind is representable here.
//!
//! That omission is the whole point of the type. A `Handle` is an index into a
//! runtime-owned arena; a plugin holding one without the store cannot resolve it,
//! and exporting the store across the ABI would put the dataset arena — and its
//! lifetime — inside the measured plugin closure. Lowering therefore resolves
//! every handle-bearing field *before* dispatch, and what crosses to a transport
//! is the already-serialized result.
//!
//! This covers the structured-dispatch transports (gRPC KServe/Riva, multipart
//! form endpoints) that consume fields rather than assembled bytes. A transport
//! that only wants bytes never sees a plan at all — it receives
//! [`TransportBody::Wire`](crate::model::exchange::transport::request::TransportBody::Wire).

use std::borrow::Cow;

use bytes::Bytes;
use serde_json::Value;
use smallvec::SmallVec;

/// A JSON object field name.
///
/// `Cow` so an endpoint passes a `&'static str` literal for free while a decomposed
/// authored body (user `extra_body`) can carry owned keys.
pub type FieldName = Cow<'static, str>;

/// An endpoint-generated literal paired with its serialized wire bytes.
///
/// Serializing at bind time rather than at dispatch keeps a cached plan splicing
/// bytes on the hot path. `wire` is absent only when that serialization failed;
/// materialization retries and surfaces the error rather than silently emitting
/// a field with no value.
#[derive(Clone, Debug)]
pub struct LiteralValue {
    value: Value,
    wire: Option<Bytes>,
}

impl LiteralValue {
    /// Bind a literal, serializing it once.
    pub fn new(value: Value) -> Self {
        // `to_vec` starts at a 128-byte `Vec` and grows by doubling, so its
        // capacity almost never equals its length. `Bytes::from(Vec)` takes the
        // free `into_boxed_slice` path *only* on that equality; otherwise it both
        // allocates a `Shared` and retains the slack, which a cached plan then
        // holds for the whole run. Right-sizing first takes the promotable
        // `Box<[u8]>` path: no allocation here, and `Shared` only if cloned.
        let wire = serde_json::to_vec(&value)
            .ok()
            .map(|bytes| Bytes::from(bytes.into_boxed_slice()));
        Self { value, wire }
    }

    /// The decoded value.
    pub const fn value(&self) -> &Value {
        &self.value
    }

    /// The serialized wire bytes, absent when binding-time serialization failed.
    pub fn wire(&self) -> Option<&Bytes> {
        self.wire.as_ref()
    }
}

impl PartialEq for LiteralValue {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl From<Value> for LiteralValue {
    fn from(value: Value) -> Self {
        Self::new(value)
    }
}

/// The value bound to one [`TransportBodyPlan`] field.
///
/// Every variant carries its own bytes. There is deliberately no segment-handle
/// variant: see the module documentation.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldValue {
    /// An endpoint-generated value serialized when it was bound.
    Literal(LiteralValue),
    /// An ordered array of already-serialized element wires, comma-joined inside
    /// `[` `]`. Serialized exactly once by the producer, never here.
    Wires(SmallVec<[Bytes; 1]>),
    /// A single pre-serialized value occupying exactly one field — a token-ID
    /// array, a complete tool definition, an already-serialized object. Spliced
    /// verbatim, in contrast to [`Wires`](FieldValue::Wires), which is an array.
    Wire(Bytes),
}

/// An ordered named-field program.
///
/// Field order is the authored order and is preserved on the wire, because some
/// endpoint dialects are order-sensitive and because a stable body serialization
/// is what makes prefix-dependent segment identity reproducible.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TransportFieldProgram {
    fields: SmallVec<[(FieldName, FieldValue); 8]>,
    exact_len: Option<usize>,
}

impl TransportFieldProgram {
    /// Build a program from its ordered fields.
    ///
    /// `exact_len` is the serialized length of the body this materializes to,
    /// when lowering could compute it; it lets an emitter reserve the finished
    /// buffer exactly once. `None` means the emitter grows its buffer normally —
    /// never that the program is invalid.
    pub fn new(fields: SmallVec<[(FieldName, FieldValue); 8]>, exact_len: Option<usize>) -> Self {
        Self { fields, exact_len }
    }

    /// The ordered fields, in wire order.
    pub fn fields(&self) -> &[(FieldName, FieldValue)] {
        &self.fields
    }

    /// The exact serialized body length, when lowering computed it.
    pub const fn exact_len(&self) -> Option<usize> {
        self.exact_len
    }
}

/// A declarative, wire-agnostic description of a request body.
///
/// Built once per turn at lowering — the run's endpoint is known at config time —
/// so dispatch only materializes it.
#[derive(Clone, Debug, PartialEq)]
pub enum TransportBodyPlan {
    /// An ordered named-field JSON object.
    Fields(Box<TransportFieldProgram>),
    /// A complete body serialized once at lowering. Dispatch clones it, which is
    /// a refcount bump rather than a buffer allocation and content copy.
    Prebuilt(Bytes),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_literal_serializes_once_at_bind_time() {
        let literal = LiteralValue::new(Value::from(7));
        assert_eq!(literal.wire().map(Bytes::as_ref), Some(b"7".as_slice()));
        assert_eq!(literal.value(), &Value::from(7));
    }

    #[test]
    fn field_order_is_the_authored_order() {
        let program = TransportFieldProgram::new(
            SmallVec::from_vec(vec![
                (
                    Cow::Borrowed("model"),
                    FieldValue::Wire(Bytes::from_static(b"\"m\"")),
                ),
                (
                    Cow::Borrowed("stream"),
                    FieldValue::Wire(Bytes::from_static(b"true")),
                ),
            ]),
            None,
        );

        assert_eq!(
            program
                .fields()
                .iter()
                .map(|(name, _value)| name.as_ref())
                .collect::<Vec<_>>(),
            ["model", "stream"]
        );
    }

    /// A plan crosses the worker hop inside an owned request, so it must be
    /// `Send + Sync`. A handle-bearing or interior-mutable variant sneaking in
    /// later breaks this as a compile error rather than at runtime.
    #[test]
    fn a_plan_stays_send_and_sync() {
        const fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TransportBodyPlan>();
    }
}
