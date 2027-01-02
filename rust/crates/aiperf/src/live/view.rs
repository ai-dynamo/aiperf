// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The presentation seam between the native `aiperf profile` parent's
//! protocol-v2 event reader and whichever live view renders the run (the
//! simple progress rows or the full dashboard).
//!
//! The event reader decodes every `RunEventV2` frame strictly into its typed
//! protocol payload and forwards it here; a view never sees raw JSON. Calls
//! arrive from the presentation-drainer (the event reader's offload thread),
//! stderr-capture, and signal threads, so every implementation is
//! `Send + Sync` and must not block for long.

use aiperf_core::protocol::runner_v2::control::ControlCommandV2;
use aiperf_core::protocol::runner_v2::event::{
    AdaptiveWindowV2, ControlResultV2, GpuTelemetryV2, LiveMetricsV2, MemoryInventoryV2,
    MetricsSnapshotV2, PhaseProgressV2, PhaseStateV2, WorkerStatusV2,
};

/// A live presentation of one native profile session.
pub(crate) trait LiveView: Send + Sync {
    /// Whether the view owns terminal rows.
    fn is_rendering(&self) -> bool;

    /// Whether a full-screen view owns the console log pane. Simple progress
    /// does not divert the oracle stdout log handler.
    fn diverts_logs(&self) -> bool {
        false
    }

    /// Execute a console callback (including deferred bootstrap logging)
    /// without racing row-based terminal redraws.
    fn with_console_suspended(&self, action: &mut dyn FnMut()) {
        action();
    }

    /// Write a complete stdout log record without racing terminal redraws.
    /// Row-based views suspend their renderer for the bounded sink write.
    fn write_console_record(
        &self,
        writer: &mut dyn std::io::Write,
        bytes: &[u8],
    ) -> std::io::Result<()> {
        writer.write_all(bytes)
    }

    /// Whether the screen stays owned after [`Self::finish`] (a sweep's
    /// dashboard outlives each run). Per-run stdout summaries must then go to
    /// the log instead.
    fn keeps_screen(&self) -> bool {
        false
    }

    /// A reliable phase lifecycle transition.
    fn on_phase_state(&self, event: &PhaseStateV2);

    /// A coalesced phase progress observation (latest wins per phase).
    fn on_phase_progress(&self, event: &PhaseProgressV2);

    /// A coalesced catalog-tag average snapshot (latest wins per scope).
    fn on_metrics_snapshot(&self, event: &MetricsSnapshotV2);

    /// A coalesced full-statistics live metric table (latest wins per scope).
    fn on_live_metrics(&self, event: &LiveMetricsV2);

    /// A coalesced execution-unit health table (latest wins).
    fn on_worker_status(&self, event: &WorkerStatusV2);

    /// A coalesced live GPU telemetry table (latest wins).
    fn on_gpu_telemetry(&self, event: &GpuTelemetryV2);

    /// A whole scoped memory inventory (latest wins; no cross-scope sums).
    fn on_memory_inventory(&self, event: &MemoryInventoryV2);

    /// One completed adaptive-scale measurement window (reliable, in order).
    fn on_adaptive_window(&self, _event: &AdaptiveWindowV2) {}

    /// The reply to any control command this session sent.
    fn on_control_result(&self, event: &ControlResultV2);

    /// The first interrupt was forwarded as a graceful cancel.
    fn on_cancel_pending(&self);

    /// A repeated interrupt asked to skip the cancellation drain.
    fn on_force(&self);

    /// A chunk of child stderr while the view is rendering.
    fn on_stderr(&self, bytes: &[u8]);

    /// The run reached its terminal event; release the terminal.
    fn finish(&self, success: bool);

    /// Release any terminal ownership; called on every exit from a trial,
    /// including error paths that never reach [`Self::finish`]. Idempotent.
    fn release(&self) {}

    /// A control command the view wants sent to the child (polled by the
    /// control writer), e.g. the dashboard enabling live GPU telemetry.
    fn take_control_command(&self) -> Option<ControlCommandV2> {
        None
    }
}
