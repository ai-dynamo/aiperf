// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation receipts for the per-turn endpoint envelope bridge.
//!
//! `BodyPlan::from_object_reserving` is the envelope build on the resident
//! lowering path (`compile_body_program` → `format_program_envelope` →
//! `build_program_envelope`). It runs once per compiled turn, so whatever it
//! allocates is multiplied by the corpus size. Two allocations are avoided:
//!
//! - a reserved field's placeholder value is never cloned or serialized (its
//!   value is discarded by the reservation itself);
//! - the owned bridge moves every key and literal value instead of cloning
//!   them when the caller built the object for this call only.
//!
//! These receipts pin both. `from_object_reserving_owned` moves the payload it
//! is handed; `from_object_reserving` keeps the borrowed contract but does not
//! serialize a value it is about to throw away. Both build the same plan, which
//! is what keeps the change from narrowing behaviour.

use aiperf_core::host_probe::allocation_probe::{AllocationProbe, AllocationSample};
use aiperf_core::segment_store::BodyPlan;
use bytes::Bytes;
use serde_json::{Map, Value, json};
use smallvec::SmallVec;

/// The four-field chat envelope, exactly as `ChatEndpoint::format_program_envelope`
/// builds it: a reserved `messages` placeholder, `model`, `stream`, and the
/// generation cap.
fn chat_envelope() -> Map<String, Value> {
    let mut payload = Map::new();
    payload.insert("messages".into(), Value::Null);
    payload.insert("model".into(), Value::String("benchmark-model".into()));
    payload.insert("stream".into(), Value::Bool(true));
    payload.insert("max_completion_tokens".into(), json!(256));
    payload
}

fn message_wires() -> SmallVec<[Bytes; 1]> {
    [Bytes::from_static(br#"{"role":"user","content":"hi"}"#)]
        .into_iter()
        .collect()
}

/// Report the receipt so a failing bound is diagnosable from the log alone.
fn receipt(case: &str, sample: AllocationSample) -> u64 {
    println!(
        "AIPERF_ALLOCATION_SAMPLE {}",
        json!({
            "case": case,
            "allocation_count": sample.allocation_count,
            "allocated_bytes": sample.allocated_bytes,
        })
    );
    sample.allocation_count
}

/// The borrowed bridge keeps cloning the payload it is handed, so its receipt
/// stays above the owned bridge's. What it must not do is serialize the
/// reserved placeholder: that value is discarded by the reservation, and
/// serializing it costs a `to_vec` plus the right-sizing realloc, per turn.
///
/// The bound is the count with the placeholder serialized, minus those two
/// allocations, so serializing the placeholder exceeds it.
const BORROWED_ALLOCATIONS: u64 = 11;

/// The owned bridge moves the four keys and the three literal values it keeps
/// (the reserved placeholder contributes none), so the only allocations left
/// are the two each literal spends on `to_vec` and its right-sizing realloc.
const OWNED_ALLOCATIONS: u64 = 6;

#[test]
fn borrowed_bridge_does_not_serialize_the_reserved_placeholder() {
    let payload = chat_envelope();
    let probe = AllocationProbe::start();
    let plan = BodyPlan::from_object_reserving(&payload, &["messages"]).unwrap();
    let sample = probe.finish();
    let count = receipt("from_object_reserving", sample);

    assert!(
        matches!(plan, BodyPlan::Fields(_)),
        "the bridge builds an ordered field plan"
    );
    assert!(
        count <= BORROWED_ALLOCATIONS,
        "the borrowed bridge cloned and serialized the reserved placeholder: \
         saw {count} allocations, bound {BORROWED_ALLOCATIONS}"
    );
}

#[test]
fn owned_bridge_moves_the_payload_instead_of_cloning_it() {
    let payload = chat_envelope();
    let probe = AllocationProbe::start();
    let plan = BodyPlan::from_object_reserving_owned(payload, &["messages"]).unwrap();
    let sample = probe.finish();
    let count = receipt("from_object_reserving_owned", sample);

    assert!(
        matches!(plan, BodyPlan::Fields(_)),
        "the bridge builds an ordered field plan"
    );
    assert!(
        count <= OWNED_ALLOCATIONS,
        "the owned bridge cloned the payload it was handed: saw {count} \
         allocations, bound {OWNED_ALLOCATIONS}"
    );
}

/// The fast path is only allowed to remove work, never behaviour: the owned
/// bridge must build the same plan, in the same field order, materializing to
/// the same bytes as the borrowed one.
#[test]
fn owned_and_borrowed_bridges_build_the_same_plan() {
    let payload = chat_envelope();
    let mut borrowed = BodyPlan::from_object_reserving(&payload, &["messages"]).unwrap();
    let mut owned = BodyPlan::from_object_reserving_owned(payload, &["messages"]).unwrap();

    assert_eq!(owned, borrowed, "the two bridges must build the same plan");

    borrowed.fill_reserved("messages", message_wires()).unwrap();
    owned.fill_reserved("messages", message_wires()).unwrap();
    assert_eq!(
        owned.materialize_standalone().unwrap(),
        borrowed.materialize_standalone().unwrap(),
        "the two bridges must materialize the same body"
    );
}

/// A reserved name the payload never declared is still an error, and the owned
/// bridge must not lose that check while skipping the placeholder.
#[test]
fn owned_bridge_still_refuses_a_reservation_with_no_position() {
    let payload = chat_envelope();
    let error = BodyPlan::from_object_reserving_owned(payload, &["mesages"]) // codespell:ignore
        .unwrap_err();
    assert!(
        error.to_string().contains("declares no such field"),
        "unexpected error: {error}"
    );
}
