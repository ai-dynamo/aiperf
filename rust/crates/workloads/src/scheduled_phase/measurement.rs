// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral finalization of an injected native report observer.

use crate::scheduling::scheduled::{ScheduledRunReport, ScheduledRuntime, UserControlSnapshot};
use aiperf_core::model::metrics::observer_metadata::NativeReportObserver;

/// Freeze `runtime` at `end_ns` and finalize `native_metrics` at the same boundary.
pub fn finish_native_at(
    runtime: &ScheduledRuntime,
    native_metrics: &dyn NativeReportObserver,
    end_ns: i64,
    strategy: impl Into<String>,
    user_control: Option<UserControlSnapshot>,
) -> ScheduledRunReport {
    let finalizer = native_metrics.take_finalizer_at(end_ns);
    runtime.finish_at_with(end_ns, strategy, user_control, finalizer)
}
