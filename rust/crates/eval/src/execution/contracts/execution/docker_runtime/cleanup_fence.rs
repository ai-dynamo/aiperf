// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The Docker command cleanup fence bounding shared-client teardown.

use super::*;

/// Shared completion fence for a cancelled guarded Docker exec and its exact remote container.
///
/// The client and remote cleanup run on an OS-owned worker so Tokio shutdown cannot silently
/// abandon the operation. The bounded waiter retains typed terminal uncertainty on failure.
pub struct DockerCommandCleanupFence {
    pub(super) container: String,
    pub(super) phase: EvalExecutionPhase,
    result: Mutex<Option<Result<(), EvalExecutionError>>>,
    ready: Condvar,
}

impl DockerCommandCleanupFence {
    pub fn new(container: String, phase: EvalExecutionPhase) -> Self {
        Self {
            container,
            phase,
            result: Mutex::new(None),
            ready: Condvar::new(),
        }
    }

    pub fn complete(&self, result: Result<(), EvalExecutionError>) {
        let mut state = self
            .result
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *state = Some(result);
        self.ready.notify_all();
    }

    pub fn wait(&self, timeout: Duration) -> Result<(), EvalExecutionError> {
        let uncertain = || EvalExecutionError::TerminalUncertainty {
            phase: self.phase,
            container: self.container.clone(),
            reason: "cancelled Docker command cleanup fence did not settle".to_owned(),
        };
        let clock = RealClock::new();
        let deadline = clock
            .now_ns()
            .saturating_add(timeout.as_nanos().min(i64::MAX as u128) as i64);
        let mut state = self.result.lock().map_err(|_| uncertain())?;
        while state.is_none() {
            let remaining = deadline.saturating_sub(clock.now_ns());
            if remaining <= 0 {
                return Err(uncertain());
            }
            let (next, _) = self
                .ready
                .wait_timeout(state, Duration::from_nanos(remaining as u64))
                .map_err(|_| uncertain())?;
            state = next;
        }
        state.as_ref().ok_or_else(uncertain)?.clone()
    }
}
