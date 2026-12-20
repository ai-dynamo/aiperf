// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `register!` places values in a caller-owned `linkme` slice.

#[derive(Debug, PartialEq, Eq)]
struct Entry {
    name: &'static str,
    rank: u32,
}

#[linkme::distributed_slice]
static ENTRIES: [Entry];

// The element type holds a reference: a slice of plain integers can be
// emitted as a read-only section that the linker keeps apart from the
// slice's writable bounds, leaving the slice empty.
#[linkme::distributed_slice]
static SINGLE: [&'static str];

aiperf_core::register! {
    slice: SINGLE,
    ty: &'static str,
    value: "only",
}

// Two registrations in one module: the anonymous `const` scopes each
// `static`, so the names cannot collide.
aiperf_core::register! {
    slice: ENTRIES,
    ty: Entry,
    value: Entry { name: "alpha", rank: 1 },
}
aiperf_core::register! {
    slice: ENTRIES,
    ty: Entry,
    value: Entry { name: "beta", rank: 2 },
}

#[test]
fn register_places_value_in_slice() {
    assert_eq!(SINGLE.iter().copied().collect::<Vec<_>>(), ["only"]);
}

#[test]
fn two_registrations_in_one_module_do_not_collide() {
    let mut entries: Vec<&Entry> = ENTRIES.iter().collect();
    entries.sort_by_key(|entry| entry.rank);
    assert_eq!(
        entries,
        [
            &Entry {
                name: "alpha",
                rank: 1
            },
            &Entry {
                name: "beta",
                rank: 2
            },
        ]
    );
}
