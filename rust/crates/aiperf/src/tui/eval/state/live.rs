// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trials executing now: when each started, its stage, and its activity.

use std::collections::BTreeMap;

use crate::tui::eval::model::{Activity, Budget, Stage, TrialRowLocation};

/// One executing trial.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveTrial {
    /// Monotonic seconds it started (`None` when replayed: start unknown).
    pub started: Option<f64>,
    /// Its current stage, once reported.
    pub stage: Option<Stage>,
    /// Monotonic seconds the stage began.
    pub stage_since: Option<f64>,
    /// Cumulative model activity.
    pub activity: Activity,
    /// Its budgets, once its session opened.
    pub budget: Budget,
    /// It reruns verification only.
    pub is_verify_only: bool,
}

/// Trials executing now, keyed by trial.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveTrials {
    trials: BTreeMap<TrialRowLocation, LiveTrial>,
    /// Most trials seen executing at once in this pass.
    pub peak: usize,
}

impl LiveTrials {
    /// A trial started at `mono` (`None` when replayed).
    pub fn started(&mut self, at: TrialRowLocation, is_verify_only: bool, mono: Option<f64>) {
        self.trials.insert(
            at,
            LiveTrial {
                started: mono,
                stage: None,
                stage_since: mono,
                activity: Activity::default(),
                budget: Budget::default(),
                is_verify_only,
            },
        );
        if mono.is_some() {
            self.peak = self.peak.max(self.trials.len());
        }
    }

    /// A live trial entered `stage` at `mono`.
    pub fn stage(&mut self, at: TrialRowLocation, stage: Stage, mono: f64) {
        if let Some(live) = self.trials.get_mut(&at)
            && live.stage != Some(stage)
        {
            live.stage = Some(stage);
            live.stage_since = Some(mono);
        }
    }

    /// A live trial's budgets.
    pub fn budget(&mut self, at: TrialRowLocation, budget: Budget) {
        if let Some(live) = self.trials.get_mut(&at) {
            live.budget = budget;
        }
    }

    /// A live trial's cumulative activity.
    pub fn activity(&mut self, at: TrialRowLocation, activity: Activity) {
        if let Some(live) = self.trials.get_mut(&at) {
            live.activity = activity;
        }
    }

    /// The live state of `at`.
    #[must_use]
    pub fn get(&self, at: TrialRowLocation) -> Option<&LiveTrial> {
        self.trials.get(&at)
    }

    /// Remove a finished trial, returning its live state.
    pub fn finished(&mut self, at: TrialRowLocation) -> Option<LiveTrial> {
        self.trials.remove(&at)
    }

    /// Forget every live trial (the journal closed).
    pub fn clear(&mut self) {
        self.trials.clear();
    }

    /// Executing trials, oldest start first, then by trial identity.
    #[must_use]
    pub fn by_start(&self) -> Vec<(TrialRowLocation, &LiveTrial)> {
        let mut rows: Vec<_> = self.trials.iter().map(|(k, v)| (*k, v)).collect();
        rows.sort_by(|(ak, a), (bk, b)| {
            a.started
                .unwrap_or(f64::NEG_INFINITY)
                .total_cmp(&b.started.unwrap_or(f64::NEG_INFINITY))
                .then(ak.cmp(bk))
        });
        rows
    }

    /// Number executing.
    #[must_use]
    pub fn len(&self) -> usize {
        self.trials.len()
    }

    /// Whether none execute.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.trials.is_empty()
    }

    /// Executing trials per stage (unreported stages count as `None`).
    #[must_use]
    pub fn stage_counts(&self) -> BTreeMap<Option<Stage>, usize> {
        let mut counts = BTreeMap::new();
        for live in self.trials.values() {
            *counts.entry(live.stage).or_default() += 1;
        }
        counts
    }

    /// Activity summed over the executing trials.
    #[must_use]
    pub fn activity_sum(&self) -> Activity {
        self.trials
            .values()
            .fold(Activity::default(), |sum, live| add(sum, live.activity))
    }
}

/// Two activity totals added (the latest latency of `b` wins when present).
#[must_use]
pub fn add(a: Activity, b: Activity) -> Activity {
    Activity {
        calls: a.calls.saturating_add(b.calls),
        failed_calls: a.failed_calls.saturating_add(b.failed_calls),
        input_tokens: a.input_tokens.saturating_add(b.input_tokens),
        output_tokens: a.output_tokens.saturating_add(b.output_tokens),
        last_latency_s: b.last_latency_s.or(a.last_latency_s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_keep_their_entry_time_and_rows_order_by_start() {
        let mut live = LiveTrials::default();
        let a = TrialRowLocation {
            repetition_row_index: 3,
            trial_index: 0,
        };
        let b = TrialRowLocation {
            repetition_row_index: 1,
            trial_index: 0,
        };
        live.started(a, false, Some(1.0));
        live.started(b, false, Some(2.0));
        live.stage(a, Stage::Agent, 5.0);
        live.stage(a, Stage::Agent, 9.0);
        assert_eq!(live.by_start()[0].0, a);
        assert_eq!(live.by_start()[0].1.stage_since, Some(5.0));
        live.activity(
            b,
            Activity {
                calls: 2,
                input_tokens: 10,
                ..Activity::default()
            },
        );
        assert_eq!(live.activity_sum().calls, 2);
        assert_eq!(live.peak, 2);
        assert!(live.finished(a).is_some());
        assert_eq!(live.len(), 1);
    }
}
