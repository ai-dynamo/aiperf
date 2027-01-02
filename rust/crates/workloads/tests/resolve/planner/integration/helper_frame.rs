// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native oversized helper frame termination proof.

use std::process::Stdio;

use aiperf_workloads::resolve::planner::PlannerError;
use aiperf_workloads::resolve::planner::integration_support::{
    configure_helper_process_group, max_frame_bytes, session_from_child,
};
use tokio::process::Command;
use tokio::time::{Duration, timeout};

#[tokio::test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn oversized_helper_frame_terminates_before_its_tail_can_be_reused() {
    let mut command = Command::new("python3");
    command
        .arg("-c")
        .arg(format!(
            "import sys,time; sys.stdout.write('x'*{}); sys.stdout.flush(); time.sleep(60)",
            max_frame_bytes() + 2
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    configure_helper_process_group(&mut command);
    let mut child = command.spawn().expect("spawn oversized frame helper");
    let stdin = child.stdin.take().expect("helper stdin");
    let stdout = child.stdout.take().expect("helper stdout");
    let mut session = session_from_child(child, stdin, stdout);

    assert!(matches!(
        session.read_frame().await,
        Err(PlannerError::FrameTooLarge(_))
    ));
    timeout(Duration::from_secs(1), session.child.wait())
        .await
        .expect("oversized helper must be terminated")
        .expect("wait for oversized helper");
}
