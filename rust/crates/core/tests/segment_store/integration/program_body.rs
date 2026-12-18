// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Body sinks keep identical bytes across fragment budgets and partial writes.

use std::io::IoSlice;
use std::sync::Arc;

use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::body::{
    ContiguousBody, MAX_BODY_SLICES, StorePin, VectoredBodySink, configured_body_max_slices,
};
use aiperf_core::segment_store::program::{BodySink, ByteView};
use bytes::{Buf, Bytes};

#[test]
fn pinned_body_inventory_counts_shared_backing_once() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::pinned_body_inventory_counts_shared_backing_once"
        ),
        &[("AIPERF_BODY_MAX_SLICES", None)],
    ) {
        return;
    }
    use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
    use aiperf_core::host_probe::memory_footprint::MemoryTracker;
    use aiperf_core::segment_store::body_plan::RequestBody;

    let mut builder = LayeredSegmentBuilder::new();
    let handle = builder.intern_raw(Bytes::from("s".repeat(4096))).unwrap();
    let store = Arc::new(builder.freeze().unwrap());
    let pin = StorePin::new(store.clone());
    let mut sink = VectoredBodySink::new(pin.clone());
    sink.view(ByteView::new(store.as_ref(), handle).unwrap());
    sink.inline(b",");
    sink.owned(&Bytes::from("d".repeat(1024)));
    let RequestBody::Views(body) = RequestBody::views(sink.finish().unwrap()).unwrap() else {
        panic!("completed body must retain its views");
    };
    let mut single = MemoryTracker::default();
    body.record_memory(&mut single);
    let single = single.finish();
    let mut shared = MemoryTracker::default();
    body.record_memory(&mut shared);
    body.clone().record_memory(&mut shared);
    pin.record_memory(&mut shared);
    let shared = shared.finish();
    assert_eq!(single.accounted_bytes, shared.accounted_bytes);
    assert_eq!(single.shared_objects, shared.shared_objects);
    assert!(single.untracked_owners.is_empty());
    for name in [
        "program.body.pin_owner",
        "program.body.fragments",
        "program.body.inline",
        "program.body.dynamic_wire",
    ] {
        assert!(
            single.components.iter().any(|row| row.name == name),
            "missing {name}"
        );
    }
}

#[test]
fn views_survive_snapshot_owner_drop_and_partial_vectored_writes() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::views_survive_snapshot_owner_drop_and_partial_vectored_writes"
        ),
        &[("AIPERF_BODY_MAX_SLICES", None)],
    ) {
        return;
    }
    let mut builder = LayeredSegmentBuilder::new();
    let message = format!(r#"{{"role":"user","content":"{}"}}"#, "x".repeat(1024));
    let handle = builder.intern_raw(Bytes::from(message.clone())).unwrap();
    let store = Arc::new(builder.freeze().unwrap());
    let view = ByteView::new(store.as_ref(), handle).unwrap();
    let pin = StorePin::new(store.clone());
    let mut sink = VectoredBodySink::new(pin);
    sink.inline(b"{\"messages\":[");
    sink.message();
    sink.view(view);
    sink.message();
    sink.owned(&Bytes::from_static(
        br#"{"role":"assistant","content":"ok"}"#,
    ));
    sink.inline(b"]}");
    let expected =
        format!(r#"{{"messages":[{message},{{"role":"assistant","content":"ok"}}]}}"#).into_bytes();
    let mut body = sink.finish().unwrap();
    drop(store);
    assert_eq!(body.remaining(), expected.len());
    assert_eq!(body.slice_count(), 3);
    let mut out = Vec::new();
    while body.has_remaining() {
        let count = {
            // This fixture produces at most 64 slices, so a 64-entry buffer
            // drains it. The budget is not a usable array length: it defaults
            // to `usize::MAX`, which is not a size any array can have.
            let mut slices = [IoSlice::new(&[]); 64];
            let count = body.chunks_vectored(&mut slices);
            let mut budget = 17;
            let mut consumed = 0;
            for slice in &slices[..count] {
                let take = budget.min(slice.len());
                out.extend_from_slice(&slice[..take]);
                consumed += take;
                budget -= take;
                if budget == 0 {
                    break;
                }
            }
            consumed
        };
        body.advance(count);
    }
    assert_eq!(body.chunk(), b"");
    assert_eq!(body.slice_count(), 0);
    assert_eq!(out, expected);
}

#[test]
fn fragment_budget_defaults_to_unbounded_and_retains_every_view() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::fragment_budget_defaults_to_unbounded_and_retains_every_view"
        ),
        &[("AIPERF_BODY_MAX_SLICES", None)],
    ) {
        return;
    }
    assert_eq!(configured_body_max_slices().unwrap(), MAX_BODY_SLICES);
    assert_fragment_budget();
}

#[test]
fn fragment_budget_falls_back_to_one_identical_contiguous_slice() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::fragment_budget_falls_back_to_one_identical_contiguous_slice"
        ),
        // The collapse this test asserts needs a finite budget; the unset default
        // is unbounded and would retain every view instead.
        &[("AIPERF_BODY_MAX_SLICES", Some("63"))],
    ) {
        return;
    }
    assert_eq!(configured_body_max_slices().unwrap(), 63);
    assert_fragment_budget();
}

#[test]
fn configured_budget_retains_large_bodies_and_caches_success() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::configured_budget_retains_large_bodies_and_caches_success"
        ),
        &[("AIPERF_BODY_MAX_SLICES", Some("4096"))],
    ) {
        return;
    }
    assert_eq!(configured_body_max_slices().unwrap(), 4096);
    assert_fragment_budget();
    // The isolated child runs one test on one thread and starts no background work.
    unsafe { std::env::set_var("AIPERF_BODY_MAX_SLICES", "0") };
    assert_eq!(configured_body_max_slices().unwrap(), 4096);
}

#[test]
fn configured_budget_caches_invalid_settings_and_rejects_materialization() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::configured_budget_caches_invalid_settings_and_rejects_materialization"
        ),
        &[("AIPERF_BODY_MAX_SLICES", Some("0"))],
    ) {
        return;
    }
    let error = configured_body_max_slices().unwrap_err().to_string();
    assert!(error.contains("AIPERF_BODY_MAX_SLICES"));
    // The isolated child runs one test on one thread and starts no background work.
    unsafe { std::env::set_var("AIPERF_BODY_MAX_SLICES", "4096") };
    assert_eq!(configured_body_max_slices().unwrap_err().to_string(), error);
    let store = Arc::new(LayeredSegmentBuilder::new().freeze().unwrap());
    let mut sink = VectoredBodySink::new(StorePin::new(store));
    sink.inline(b"{}");
    assert_eq!(sink.finish().err().unwrap().to_string(), error);
}

fn assert_fragment_budget() {
    let limit = configured_body_max_slices().unwrap();
    for messages in [0, 1, 16, 31, 32, 63, 64, 128] {
        let mut builder = LayeredSegmentBuilder::new();
        let wire = Bytes::from(format!(r#"{{"content":"{}"}}"#, "x".repeat(4096)));
        let handle = builder.intern_raw(wire.clone()).unwrap();
        let store = Arc::new(builder.freeze().unwrap());
        let view = ByteView::new(store.as_ref(), handle).unwrap();
        let mut vectored = VectoredBodySink::new(StorePin::new(store.clone()));
        let mut contiguous = ContiguousBody::new(
            store.as_ref(),
            messages * wire.len() + messages.saturating_sub(1) + 2,
        );
        for sink in [&mut vectored as &mut dyn BodySink, &mut contiguous] {
            sink.inline(b"[");
            for _ in 0..messages {
                sink.message();
                sink.view(view);
            }
            sink.inline(b"]");
        }
        let body = vectored.finish().unwrap();
        assert!(body.slice_count() <= limit);
        if 2 * messages + 1 > limit {
            assert_eq!(body.slice_count(), 1);
        } else {
            assert_eq!(body.slice_count(), 2 * messages + 1);
        }
        let expected = contiguous.finish().unwrap();
        assert_eq!(body.remaining(), expected.len());
        let pointer = body.chunk().as_ptr();
        let request = aiperf_core::segment_store::body_plan::RequestBody::views(body).unwrap();
        if 2 * messages + 1 > limit {
            let aiperf_core::segment_store::body_plan::RequestBody::Wire(bytes) = &request else {
                panic!("over-budget fallback must cross the boundary already contiguous");
            };
            assert_eq!(
                bytes.as_ptr(),
                pointer,
                "fallback must move, not copy, the contiguous allocation"
            );
        }
        assert_eq!(request.into_wire().unwrap(), expected);
    }
}

#[test]
fn contiguous_sink_rejects_wrong_lengths_and_buffers_are_send() {
    fn assert_send<T: Send>() {}
    assert_send::<StorePin>();
    assert_send::<aiperf_core::segment_store::program::body::VectoredBody>();
    let store = LayeredSegmentBuilder::new().freeze().unwrap();
    let mut too_short = ContiguousBody::new(&store, 1);
    too_short.inline(b"{}");
    assert!(too_short.finish().is_err());
    let mut too_long = ContiguousBody::new(&store, 3);
    too_long.inline(b"{}");
    assert!(too_long.finish().is_err());
    let mut exact = ContiguousBody::new(&store, 2);
    exact.inline(b"{}");
    assert_eq!(exact.finish().unwrap(), b"{}"[..]);
}

#[test]
fn empty_fragments_and_small_fragments_coalesce() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::empty_fragments_and_small_fragments_coalesce"
        ),
        &[("AIPERF_BODY_MAX_SLICES", None)],
    ) {
        return;
    }
    let store = Arc::new(LayeredSegmentBuilder::new().freeze().unwrap());
    let mut sink = VectoredBodySink::new(StorePin::new(store));
    sink.inline(b"");
    sink.owned(&Bytes::new());
    let empty = sink.finish().unwrap();
    assert_eq!(empty.remaining(), 0);
    assert_eq!(empty.chunks_vectored(&mut []), 0);
    let store = Arc::new(LayeredSegmentBuilder::new().freeze().unwrap());
    let mut sink = VectoredBodySink::new(StorePin::new(store));
    sink.inline(b"[");
    for _ in 0..256 {
        sink.message();
        sink.owned(&Bytes::from_static(b"{}"));
    }
    sink.inline(b"]");
    let body = sink.finish().unwrap();
    assert_eq!(body.slice_count(), 1);
    assert_eq!(body.remaining(), 256 * 3 + 1);
}
