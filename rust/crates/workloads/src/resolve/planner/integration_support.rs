// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual process and session seams for native helper integration proofs.

use tokio::io::BufReader;
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use super::PlannerSession;

/// The production response frame limit, in bytes.
pub fn max_frame_bytes() -> usize {
    super::MAX_FRAME_BYTES
}

/// Apply the production helper process-group setup to the supplied command.
pub fn configure_helper_process_group(command: &mut Command) {
    super::configure_helper_process_group(command);
}

/// Adopt a real fixture child and its already-owned protocol pipes.
pub fn session_from_child(child: Child, stdin: ChildStdin, stdout: ChildStdout) -> PlannerSession {
    PlannerSession {
        child,
        stdin,
        stdout: BufReader::new(stdout),
    }
}
