// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerf owns the scrape cadence; the host supplies the sampled values.

use crate::hosted::{EmbedError, executor::EmbedExecutor};
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use std::rc::Rc;

/// The sampling task cannot outlive the workload, including halt and failure.
pub struct ScrapeSchedule(Option<tokio::task::AbortHandle>);

impl ScrapeSchedule {
    pub fn start(
        interval_ns: Option<i64>,
        clock: Rc<SimClock>,
        executor: Rc<EmbedExecutor>,
    ) -> Result<Self, EmbedError> {
        let Some(interval) = interval_ns else {
            return Ok(Self(None));
        };
        if interval <= 0 {
            return Err(EmbedError::Unsupported {
                what: "server_metrics.collection_interval_ns".into(),
                why: "the simulated scrape interval must be positive".into(),
            });
        }
        let task = tokio::task::spawn_local(async move {
            let mut at = clock.now_ns();
            loop {
                executor.request_scrape();
                let Some(next) = at.checked_add(interval) else {
                    break;
                };
                clock.clone().sleep_until(next).await;
                at = next;
            }
        });
        Ok(Self(Some(task.abort_handle())))
    }
}

impl Drop for ScrapeSchedule {
    fn drop(&mut self) {
        if let Some(task) = self.0.take() {
            task.abort();
        }
    }
}
