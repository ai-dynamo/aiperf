// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Boundary values for declarative request bodies.

use std::borrow::Cow;

use crate::host_probe::memory_footprint::MemoryFootprintSource;
use crate::host_probe::memory_footprint::MemoryTracker;
use bytes::Bytes;
use serde_json::Value;
use smallvec::SmallVec;

use crate::model::exchange::endpoint::{CurrentTurnBoundary, Handle};
use crate::model::exchange::transport::LiteralValue;

/// A JSON object field name. `Cow` so endpoints pass `&'static str` literals for
/// free while a runtime decompose can carry owned keys (user `extra_body`).
pub type FieldName = Cow<'static, str>;

/// The value bound to one [`BodyPlan`] field.
///
/// Content remains a segment reference or pre-serialized wire. Values generated
/// by an endpoint without a content segment use [`Literal`].
///
/// [`Literal`]: FieldValue::Literal
#[derive(Debug, Clone, PartialEq)]
pub enum FieldValue {
    /// An endpoint-generated value with no content segment, serialized when bound.
    Literal(LiteralValue),
    /// One pre-serialized content segment (system block, tools, a nested body).
    Segment(Handle),
    /// An ordered array of message segments, comma-joined inside `[` `]`.
    Segments(SmallVec<[Handle; 1]>),
    /// An ordered array of already-serialized message wires not interned in the
    /// frozen store, including dynamic or live-continuation content. Spliced
    /// identically to [`Segments`](FieldValue::Segments); the materializer needs
    /// no store lookup. Serialized exactly once by the producer, never here.
    Wires(SmallVec<[Bytes; 1]>),
    /// A single pre-serialized field value occupying exactly one field — a token
    /// ID array, a complete tool definition, an already-serialized object. Spliced
    /// verbatim by the emitter; distinct from [`Segment`](FieldValue::Segment)
    /// which needs a store lookup, and from [`Wires`](FieldValue::Wires) which is
    /// an array of elements.
    Wire(Bytes),
    /// A slot that holds a field's ordinal position until
    /// [`fill_reserved`](BodyPlan::fill_reserved) supplies its wires.
    ///
    /// A dialect that builds its body as a `serde_json::Map` gets field order
    /// from insertion order, so the message field has to be inserted *before*
    /// the fields that follow it — but its wires are assembled separately and
    /// are not a `Value`. `Reserved` is that position, and it has no
    /// serialization: materializing one is an error rather than an empty array,
    /// so a forgotten or misspelled fill fails loudly instead of dispatching a
    /// body with no messages.
    Reserved,
    /// A per-turn output-token limit, written in its compiled field position.
    OutputTokenLimit,
}

/// Small per-turn values bound while a shared request envelope is emitted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestBindings {
    /// The node's generation cap; required by an output-token-limit field.
    pub output_token_limit: Option<u32>,
}

/// An ordered named-field program plus the exact serialized length of the body
/// it materializes to.
///
/// `exact_len` lets the emitter reserve the finished body once. It is absent
/// while a segment-store lookup or unfilled reserved slot makes the length
/// unknown; per-dispatch overrides are not part of the cached value.
#[derive(Debug, Clone)]
pub struct FieldProgram {
    fields: SmallVec<[(FieldName, FieldValue); 8]>,
    exact_len: Option<usize>,
    /// How many trailing items of the endpoint's message array belong to the
    /// current (last authored) turn, plus the merge details a continuation
    /// rewrite must undo.
    ///
    /// A dialect whose continuation rewrite must keep the authored current
    /// turn cannot recover this from the flattened array: an authored
    /// assistant item inside the current row is indistinguishable from a
    /// generated one in a prior row. `None` means the dialect carries no
    /// message-array turn boundary.
    current_turn_boundary: Option<CurrentTurnBoundary>,
}

/// A declarative, wire-agnostic description of a request body.
///
/// Built once per turn at lowering (the run's endpoint is known at config
/// time); dispatch only *materializes* it. A [`Raw`](BodyPlan::Raw) plan is the
/// degenerate whole-body case (recorded `raw_payload` replay / a complete
/// prebuilt body); a [`Fields`](BodyPlan::Fields) plan is an ordered named-field
/// JSON object assembled by the shared materializer.
#[derive(Debug, Clone, PartialEq)]
// A `BodyPlan` is built once per turn at lowering, never in a hot per-dispatch
// loop, so the size gap between the tiny `Raw` handle and the inline field list
// is immaterial; the `;8` inline capacity avoids reallocation for typical bodies.
#[allow(clippy::large_enum_variant)]
pub enum BodyPlan {
    /// A complete prebuilt body spliced/cloned whole (the raw fast path).
    Raw(Handle),
    /// An ordered named-field JSON object.
    Fields(FieldProgram),
    /// A complete body serialized once at lowering into inline bytes, cloned
    /// whole at dispatch. Produced by [`BodyPlan::prebuilt_if_static`] for turns
    /// whose materialization carries no per-dispatch field (no `model`/`stream`/
    /// `max_tokens` tail and no overrides on the scheduled path), so dispatch is
    /// a refcount clone — no buffer allocation, no content memcpy. Distinct from
    /// [`Raw`](BodyPlan::Raw) only in that it holds inline bytes rather than a
    /// frozen-store handle, so it can be built after the segment store is frozen.
    Prebuilt(Bytes),
}

/// One request body crossing the dataset → transport boundary.
///
/// The variants are mutually exclusive by construction, so the two runtime
/// exclusivity checks the HTTP and gRPC sinks would otherwise need do not
/// exist: the illegal state is not representable.
///
/// `Send + Sync` by construction — every member is. That is load-bearing:
/// `Dispatchable` is `Send + Sync` and
/// `Request` implements it. There is no
/// interior mutability here.
#[derive(Clone, Debug, PartialEq)]
pub enum RequestBody {
    /// Assembled wire bytes. Every JSON-over-HTTP transport, every raw-payload
    /// replay, every [`Prebuilt`](BodyPlan::Prebuilt) plan, dry-run,
    /// and the distributed request fan-out see only this.
    Wire(Bytes),
    /// Immutable body slices retained by one pin, without per-fragment handle clones.
    Views(crate::model::exchange::transport::body_views::PinnedBody),
    /// A store-free field program retained for a transport that consumes
    /// structure rather than bytes (gRPC KServe/Riva, multipart form
    /// endpoints). Produced only via [`RequestBody::planned`], which rejects
    /// handle-bearing plans, so no [`Handle`] ever crosses the boundary without
    /// its store.
    Plan(std::sync::Arc<BodyPlan>),
    /// Complete application messages consumed only by the WebSocket transport.
    WebSocket(std::sync::Arc<PreparedWsOperation>),
    /// A decoded body supplied by a caller that never had a plan (accuracy
    /// benchmarks, the skeleton workload). Boxed to keep the enum small;
    /// `size_of::<serde_json::Value>()` is several times a `Bytes`.
    Value(Box<Value>),
}

// The WebSocket operation values are boundary-owned: they are store-free by
// construction, so an endpoint dialect prepares a complete operation without
// the runtime's segment arena.
pub(crate) use crate::model::exchange::endpoint::PreparedWsOperation;

impl MemoryFootprintSource for BodyPlan {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        match self {
            Self::Raw(_) => {}
            Self::Prebuilt(wire) => tracker.shared_bytes("body_plan.prebuilt", wire),
            Self::Fields(program) => {
                tracker.small_vector("body_plan.fields", &program.fields);
                for (name, field) in &program.fields {
                    if let Cow::Owned(name) = name {
                        tracker.string("body_plan.field_names", name);
                    }
                    match field {
                        FieldValue::Literal(literal) => {
                            tracker.json("body_plan.literals", literal.value());
                            if let Some(wire) = literal.wire() {
                                tracker.shared_bytes("body_plan.literal_wire", wire);
                            }
                        }
                        FieldValue::Segments(handles) => {
                            tracker.small_vector("body_plan.handles", handles)
                        }
                        FieldValue::Wires(wires) => {
                            tracker.small_vector("body_plan.wires", wires);
                            for wire in wires {
                                tracker.shared_bytes("body_plan.wire_bytes", wire);
                            }
                        }
                        FieldValue::Wire(wire) => {
                            tracker.shared_bytes("body_plan.wire_bytes", wire)
                        }
                        FieldValue::Segment(_)
                        | FieldValue::Reserved
                        | FieldValue::OutputTokenLimit => {}
                    }
                }
            }
        }
    }
}

mod plan;

pub use plan::*;
