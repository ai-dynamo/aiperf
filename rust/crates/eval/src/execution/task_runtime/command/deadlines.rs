// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Keep relative lifetimes, absolute command bounds and phase allowances independent.

use std::{rc::Rc, time::Duration};

use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;

pub(super) struct CommandDeadlines {
    authored: Option<ClockDeadline>,
    allowance: Option<ClockDeadline>,
    parent_allowance: Option<ClockDeadline>,
}

impl CommandDeadlines {
    pub(super) fn new(
        real: Rc<dyn Clock>,
        lifetime: Option<Duration>,
        allowance: Option<ClockDeadline>,
        parent_allowance: Option<ClockDeadline>,
    ) -> Self {
        Self {
            authored: lifetime.map(|duration| {
                ClockDeadline::start(real, duration.as_nanos().min(i64::MAX as u128) as u64)
            }),
            allowance,
            parent_allowance,
        }
    }

    pub(super) fn is_expired(&self) -> bool {
        [&self.authored, &self.allowance, &self.parent_allowance]
            .into_iter()
            .flatten()
            .any(|deadline| deadline.remaining_ns().is_none())
    }

    pub(super) async fn wait(&self) {
        tokio::select! {
            _ = wait_one(self.authored.as_ref()) => {},
            _ = wait_one(self.allowance.as_ref()) => {},
            _ = wait_one(self.parent_allowance.as_ref()) => {},
        }
    }
}

async fn wait_one(deadline: Option<&ClockDeadline>) {
    match deadline {
        Some(deadline) => deadline.timer().await,
        None => std::future::pending().await,
    }
}
