// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-owned capture policy for native session and credit-phase fixtures.

use std::{collections::HashMap, rc::Rc};

use aiperf_core::clock::Clock;
use aiperf_core::model::distributed::issuance::DirectIssuanceAuthority;
use {
    aiperf_engine::capture::execute::capture::RunCapture,
    aiperf_engine::capture::execute::capture_service::RunCapturePolicy,
};

pub(super) fn capture(clock: Rc<dyn Clock>) -> Rc<RunCapture> {
    Rc::new(RunCapture::from_policy(
        clock,
        0,
        aiperf_core::model::metrics::MetricsConfig::default(),
        RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: false,
            drops_agentic_overflow_records: false,
        },
        Rc::new(DirectIssuanceAuthority::new()),
        HashMap::new(),
    ))
}
