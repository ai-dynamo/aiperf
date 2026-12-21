// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pinned Harbor readiness policy shared by synchronous and native task runtimes.

use std::time::Duration;

use crate::model::wire::plan::HealthcheckPlan;

/// One readiness loop. Probe immediately; grace exempts failures, not execution.
/// The probe's start instant decides grace membership even if it finishes later.
pub struct HealthcheckSchedule {
    grace_end_ns: i64,
    start_interval: Duration,
    interval: Duration,
    timeout: Duration,
    retries: u32,
    failures: u32,
}

impl HealthcheckSchedule {
    /// Resolve Harbor's 0s/5s/5s/30s/3 defaults at environment readiness start.
    pub fn new(plan: &HealthcheckPlan, started_ns: i64) -> Self {
        let grace = plan.start_period().unwrap_or(Duration::ZERO);
        Self {
            grace_end_ns: started_ns
                .saturating_add(i64::try_from(grace.as_nanos()).unwrap_or(i64::MAX)),
            start_interval: plan.start_interval().unwrap_or(Duration::from_secs(5)),
            interval: plan.interval().unwrap_or(Duration::from_secs(5)),
            timeout: plan.timeout().unwrap_or(Duration::from_secs(30)),
            retries: plan.retries().unwrap_or(3),
            failures: 0,
        }
    }

    /// Per-probe command lifetime, independent of Agent and Verifier execution.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Delay after a proven unsuccessful probe; None means retries exhausted.
    /// A transport or identity failure is not a health result and must not call this.
    pub fn after_failure(&mut self, probe_started_ns: i64) -> Option<Duration> {
        if probe_started_ns < self.grace_end_ns {
            return Some(self.start_interval);
        }
        self.failures = self.failures.saturating_add(1);
        (self.failures < self.retries).then_some(self.interval)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> HealthcheckPlan {
        HealthcheckPlan {
            command: vec!["true".into()],
            start_period: None,
            start_interval: None,
            interval: None,
            timeout: None,
            retries: None,
        }
    }

    #[test]
    fn pinned_harbor_defaults_exhaust_exactly_three_post_grace_failures() {
        let mut schedule = HealthcheckSchedule::new(&plan(), 0);
        assert_eq!(schedule.timeout(), Duration::from_secs(30));
        assert_eq!(schedule.after_failure(0), Some(Duration::from_secs(5)));
        assert_eq!(
            schedule.after_failure(5_000_000_000),
            Some(Duration::from_secs(5))
        );
        assert_eq!(schedule.after_failure(10_000_000_000), None);
    }

    #[test]
    fn grace_uses_probe_start_and_never_spends_retry_budget() {
        let mut plan = plan();
        plan.start_period = Some(Duration::from_secs(10));
        plan.start_interval = Some(Duration::from_millis(250));
        plan.interval = Some(Duration::from_secs(2));
        plan.retries = Some(1);
        let mut schedule = HealthcheckSchedule::new(&plan, 5_000_000_000);
        for probe_start in [5_000_000_000, 8_000_000_000, 14_999_999_999] {
            assert_eq!(
                schedule.after_failure(probe_start),
                Some(Duration::from_millis(250))
            );
        }
        assert_eq!(schedule.after_failure(15_000_000_000), None);
    }
}
