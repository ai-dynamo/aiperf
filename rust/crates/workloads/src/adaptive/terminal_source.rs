// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The terminal-record feed online adaptive control samples from.

use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;

use super::RequestSample;

/// Count-free original operation samples for online adaptive control.
///
/// The scheduled dispatcher copies native scalar observations before report
/// enrichment. The phase consumes each issued UUID once through `on_sample`,
/// preserving original request-start window membership and effective admission
/// latency separately. Offline dispatchers supply no source and retain their
/// callback-observer feed; late READY rows never feed either path.
///
/// Workloads owns the contract because both sides of it live above this
/// crate: the engine's run capture and the hosted seam's executor implement
/// it, and the engine's adaptive runtime extension consumes it.
pub trait AdaptiveTerminalRecordSource {
    /// Select the operation-only feed before backend acceptance.
    fn on_adaptive_issue(&self, credit: &IssuedCredit);
    /// Consume one original operation sample, never a late enriched row.
    fn take_terminal_sample(
        &self,
        credit: &IssuedCredit,
        outcome: &TurnDispatchOutcome,
    ) -> Option<(i64, Option<RequestSample>)>;
}
