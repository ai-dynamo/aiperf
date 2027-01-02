// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Debug timeline of one routed credit under centralized dispatch.
//!
//! Enable with `AIPERF_LOG=info,aiperf_credit_timeline=trace`. The events
//! split a credit's issue-to-start lag into its hops -- issuer wake versus
//! the authored arrival, issue to route, route to worker dequeue, worker
//! materialization (and whether the body plan cache hit) -- and time the
//! issuer's handling of each returned credit report, so a stall can be
//! attributed to one stage instead of inferred from the exported
//! `credit_issued_ns`/`request_start_ns` pair. Every timestamp comes from
//! the injected [`Clock`], and a disabled timeline reads no clock at all.

use std::rc::Rc;

use uuid::Uuid;

use aiperf_core::clock::Clock;

/// The `tracing` target every credit-timeline event uses.
pub const TARGET: &str = "aiperf_credit_timeline";

/// `clock`'s current time when the credit timeline is enabled, else `None`.
pub fn stamp(clock: &dyn Clock) -> Option<i64> {
    tracing::enabled!(target: TARGET, tracing::Level::DEBUG).then(|| clock.now_ns())
}

/// Times the issuer's handling of one credit report, including any await,
/// and logs it on drop so every early `continue` is still covered.
pub struct ReportHandlingSpan<'a> {
    clock: &'a Rc<dyn Clock>,
    start_ns: i64,
    uuid: Uuid,
}

impl<'a> ReportHandlingSpan<'a> {
    /// Start timing `uuid`'s report, or `None` while the timeline is disabled.
    pub fn start(clock: &'a Rc<dyn Clock>, uuid: Uuid) -> Option<Self> {
        stamp(clock.as_ref()).map(|start_ns| Self {
            clock,
            start_ns,
            uuid,
        })
    }
}

impl Drop for ReportHandlingSpan<'_> {
    fn drop(&mut self) {
        tracing::debug!(
            target: TARGET,
            uuid = %self.uuid,
            start_ns = self.start_ns,
            handle_ns = self.clock.now_ns() - self.start_ns,
            "issuer handled credit report"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::SimClock;

    fn timeline_subscriber() -> impl tracing::Subscriber {
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new(format!(
                "{TARGET}=debug"
            )))
            .with_writer(std::io::sink)
            .finish()
    }

    #[test]
    fn disabled_timeline_reads_no_clock() {
        let clock = SimClock::new();
        let quiet = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("info"))
            .with_writer(std::io::sink)
            .finish();
        tracing::subscriber::with_default(quiet, || {
            assert_eq!(stamp(&clock), None);
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            assert!(ReportHandlingSpan::start(&clock, Uuid::nil()).is_none());
        });
    }

    #[test]
    fn enabled_timeline_stamps_the_injected_clock() {
        let clock = SimClock::new();
        clock.advance_to(42);
        tracing::subscriber::with_default(timeline_subscriber(), || {
            assert_eq!(stamp(&clock), Some(42));
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let span = ReportHandlingSpan::start(&clock, Uuid::nil()).expect("enabled");
            assert_eq!(span.start_ns, 0);
        });
    }
}
