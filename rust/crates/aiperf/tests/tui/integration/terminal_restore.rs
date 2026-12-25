// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native terminal restoration deadline proof.

use aiperf::tui::terminal::{probe_frame_gate, restore_if_active};
use std::time::Instant;

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn restore_never_deadlocks_behind_a_held_frame() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::restore_never_deadlocks_behind_a_held_frame"
        ),
        &[],
    ) {
        return;
    }
    // A panic raised mid-frame runs the restore on the thread that holds
    // the frame lock; the restore must give up waiting and return.
    let (_frame, restore_wait) = probe_frame_gate();
    let started = Instant::now();
    restore_if_active();
    let waited = started.elapsed();
    assert!(
        waited >= restore_wait && waited < restore_wait * 10,
        "{waited:?}"
    );
}
