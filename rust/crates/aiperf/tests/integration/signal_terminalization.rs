// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native signal and terminalization gate ordering proof.

use aiperf::signals::{ChildPid, install_direct_cancellation};

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn profile_signal_action_cannot_interleave_with_slot_clear() {
    let child = ChildPid::default();
    let generation = child.probe_arm();
    child.set(42);
    let (selected_sender, selected_receiver) = std::sync::mpsc::channel();
    let (release_sender, release_receiver) = std::sync::mpsc::channel();
    let (cleared_sender, cleared_receiver) = std::sync::mpsc::channel();
    let signal_child = child.clone();
    let signal_thread = std::thread::spawn(move || {
        assert!(
            signal_child.probe_profile_signal_target_action(42, generation, || {
                selected_sender
                    .send(())
                    .expect("publish selected signal action");
                release_receiver
                    .recv()
                    .expect("release selected signal action");
            })
        );
    });
    selected_receiver
        .recv_timeout(std::time::Duration::from_millis(50))
        .expect("wait for selected signal action");

    let clear_child = child.clone();
    let clear_thread = std::thread::spawn(move || {
        clear_child.clear();
        cleared_sender.send(()).expect("publish cleared child slot");
    });
    assert!(matches!(
        cleared_receiver.recv_timeout(std::time::Duration::from_millis(25)),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
    ));

    release_sender.send(()).expect("release signal action");
    signal_thread.join().expect("join signal action");
    cleared_receiver
        .recv_timeout(std::time::Duration::from_millis(50))
        .expect("clear after signal action releases its gate");
    clear_thread.join().expect("join slot clear");
    assert!(child.probe_is_clear());
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn direct_cancellation_waits_for_terminalization_boundary() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::direct_cancellation_waits_for_terminalization_boundary"
        ),
        &[],
    ) {
        return;
    }
    let owner = install_direct_cancellation().expect("install direct cancellation owner");
    let terminalization = owner.terminalization_guard();
    let request = owner.probe_cancellation_callback();
    let cancellation_thread = std::thread::spawn(request);

    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(
        !owner.is_cancelled(),
        "a signal delivered after terminalization starts must wait for its result"
    );

    drop(terminalization);
    cancellation_thread
        .join()
        .expect("join cancellation thread");
    assert!(owner.is_cancelled());
}
