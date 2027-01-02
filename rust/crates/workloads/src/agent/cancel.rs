// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The per-session cancellation pair.
//!
//! Each session holds two latches: `abort` (its token is each model call's
//! cancellation, so it cancels the in-flight call through the endpoint-owned
//! cleanup) and `stop` (no new model or tool call starts and running tool
//! calls are interrupted, but the in-flight model call is not cancelled).
//! The two constructions make a dispatcher handed `stop.token()` behave the
//! same under `aiperf profile` and eval.

use crate::agent::api::cancel::CancelLatch;

/// Whether the session runs under eval or `aiperf profile`. The latch wiring
/// is identical; the mode marks turn-zero refusal classification (profile
/// turn-zero refusals are transient no-session admissions, while eval faults
/// them as unexpected).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMode {
    /// The eval construction (`SessionCancel::eval`).
    Eval,
    /// The `aiperf profile` construction (`SessionCancel::profile`).
    Profile,
}

/// A session's cancellation pair.
#[derive(Debug, Clone)]
pub struct SessionCancel {
    /// Fires to abort the session, cancelling any in-flight model call.
    pub abort: CancelLatch,
    /// Fires to stop the session softly: no new model or tool call starts and
    /// running tool calls are interrupted, but the in-flight model call is
    /// not cancelled.
    pub stop: CancelLatch,
    /// Which construction produced this pair.
    pub mode: SessionMode,
}

impl SessionCancel {
    /// The eval construction: `stop` is a child of `abort`, so firing `abort`
    /// cancels `stop.token()` and firing `stop` cancels nothing else.
    pub fn eval() -> Self {
        let abort = CancelLatch::new();
        let stop = abort.child();
        Self {
            abort,
            stop,
            mode: SessionMode::Eval,
        }
    }

    /// The `aiperf profile` construction: `stop` is a child of the phase's
    /// `phase_stop` latch, and `abort` cascades to `stop`. Firing
    /// `phase_stop` or `abort` cancels `stop.token()`; firing `stop` cancels
    /// neither.
    pub fn profile(phase_stop: &CancelLatch) -> Self {
        let abort = CancelLatch::new();
        let stop = phase_stop.child();
        abort.cascade_to(&stop);
        Self {
            abort,
            stop,
            mode: SessionMode::Profile,
        }
    }
}

impl SessionCancel {
    /// A delegated child session's pair: `abort` is a child of this
    /// session's `abort`, `stop` is a child of this session's `stop`, and the
    /// child's `abort` cascades to its own `stop` (the same invariant both
    /// root constructions keep: an abort always stops softly too). Firing
    /// this session's `abort` or `stop` fires the child's with
    /// [`CancelSource::Parent`](aiperf_core::model::agent::cancel::CancelSource::Parent);
    /// nothing the child fires reaches this session. The mode is inherited.
    pub fn child(&self) -> Self {
        let abort = self.abort.child();
        let stop = self.stop.child();
        abort.cascade_to(&stop);
        Self {
            abort,
            stop,
            mode: self.mode,
        }
    }
}

impl Default for SessionCancel {
    fn default() -> Self {
        Self::eval()
    }
}
