// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kernel process transition proofs.

use aiperf::kube::deployment::{authority::EngineState, process::NativeEngine};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::timeout;
use std::{os::unix::process::ExitStatusExt, process::Command, rc::Rc};

#[tokio::test(flavor = "current_thread")]
async fn exact_engine_stop_resume_and_kill_require_kernel_observation() {
    let clock: Rc<dyn Clock> = RealClock::new();
    let mut command = Command::new("/bin/sleep");
    command.arg("60");
    let mut engine = NativeEngine::spawn(command).unwrap();
    assert_eq!(engine.state(), EngineState::Running);
    assert!(engine.resume().is_err());
    engine.request_pause().unwrap();
    assert_eq!(engine.state(), EngineState::StopRequested);
    let wait_clock = clock.clone();
    timeout(&clock, 5_000_000_000, async {
        while engine.poll().unwrap() != EngineState::Stopped {
            wait_clock.clone().sleep(1_000_000).await;
        }
    })
    .await
    .unwrap();
    assert!(engine.request_cancel().is_err());
    engine.resume().unwrap();
    assert_eq!(engine.state(), EngineState::Running);
    let status = engine.kill_and_reap(clock, 5_000_000_000).await.unwrap();
    assert_eq!(status.signal(), Some(libc::SIGKILL));
    assert_eq!(engine.poll().unwrap(), EngineState::Exited);
}

#[tokio::test(flavor = "current_thread")]
async fn revoked_stopped_engine_is_killed_without_resuming_to_drain() {
    let clock: Rc<dyn Clock> = RealClock::new();
    let mut command = Command::new("/bin/sleep");
    command.arg("60");
    let mut engine = NativeEngine::spawn(command).unwrap();
    engine.request_pause().unwrap();
    let poll_clock = clock.clone();
    timeout(&clock, 5_000_000_000, async {
        while engine.poll().unwrap() != EngineState::Stopped {
            poll_clock.clone().sleep(1_000_000).await;
        }
    })
    .await
    .unwrap();
    let status = engine.kill_and_reap(clock, 5_000_000_000).await.unwrap();
    assert_eq!(status.signal(), Some(libc::SIGKILL));
    assert_eq!(engine.state(), EngineState::Exited);
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_status_wins_over_an_unacknowledged_stop() {
    let clock: Rc<dyn Clock> = RealClock::new();
    let mut command = Command::new("/bin/sleep");
    command.arg("60");
    let mut engine = NativeEngine::spawn(command).unwrap();
    engine.request_pause().unwrap();
    assert_eq!(engine.state(), EngineState::StopRequested);
    let status = engine.kill_and_reap(clock, 5_000_000_000).await.unwrap();
    assert_eq!(status.signal(), Some(libc::SIGKILL));
    assert_eq!(engine.poll().unwrap(), EngineState::Exited);
}

#[tokio::test(flavor = "current_thread")]
async fn observed_exit_is_retained_without_pid_absence_inference() {
    let clock: Rc<dyn Clock> = RealClock::new();
    let command = Command::new("/bin/true");
    let mut engine = NativeEngine::spawn(command).unwrap();
    let poll_clock = clock.clone();
    timeout(&clock, 5_000_000_000, async {
        while engine.poll().unwrap() != EngineState::Exited {
            poll_clock.clone().sleep(1_000_000).await;
        }
    })
    .await
    .unwrap();
    assert!(engine.exit_status().unwrap().success());
    assert_eq!(engine.poll().unwrap(), EngineState::Exited);
}
