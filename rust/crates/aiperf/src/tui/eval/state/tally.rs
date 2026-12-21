// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Running distributions over finished trials: rewards, stop reasons,
//! completed model activity, and the completion timeline.

use std::collections::{BTreeMap, VecDeque};

use crate::tui::eval::model::{Activity, Outcome};
use crate::tui::eval::state::live::add;

/// Reward histogram buckets over `[0, 1]`.
pub const REWARD_BUCKETS: usize = 10;

/// Timeline points kept; older points are thinned to every other one.
pub const MAX_TIMELINE: usize = 2048;

/// One completion-timeline point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimelinePoint {
    /// Elapsed suite seconds.
    pub at: f64,
    /// Trials with a terminal by then.
    pub finished: usize,
    /// Of those, passed.
    pub passed: usize,
    /// Of those, scored (passed or failed).
    pub scored: usize,
}

/// Distributions over every finished trial of this pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tally {
    /// Scored rewards by bucket (`[0, 0.1)`, ..., `[0.9, 1.0]`).
    pub rewards: [usize; REWARD_BUCKETS],
    /// Rewards outside `[0, 1]`.
    pub rewards_out_of_range: usize,
    /// Sum and count of scored rewards (mean reward).
    pub reward_sum: f64,
    /// Scored rewards counted.
    pub reward_count: usize,
    /// Agent stop reasons, by label.
    pub stops: BTreeMap<String, usize>,
    /// Model activity of finished trials.
    pub activity: Activity,
    /// Recent sampled call latencies (seconds), newest last: one per
    /// activity sample, so a burst coalesced into one frame contributes its
    /// latest call.
    pub latencies: VecDeque<f64>,
    /// Completion timeline, oldest first.
    pub timeline: Vec<TimelinePoint>,
}

/// Latencies kept for the percentile readout.
const MAX_LATENCIES: usize = 512;

impl Tally {
    /// Fold one finished trial.
    pub fn finished(&mut self, outcome: &Outcome, reward: Option<f64>, stop: Option<&str>) {
        if outcome.is_scored()
            && let Some(reward) = reward.filter(|r| r.is_finite())
        {
            self.reward_sum += reward;
            self.reward_count += 1;
            if (0.0..=1.0).contains(&reward) {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let bucket = ((reward * REWARD_BUCKETS as f64) as usize).min(REWARD_BUCKETS - 1);
                self.rewards[bucket] += 1;
            } else {
                self.rewards_out_of_range += 1;
            }
        }
        if let Some(stop) = stop {
            *self.stops.entry(stop.to_owned()).or_default() += 1;
        }
    }

    /// Fold one finished trial's model activity.
    pub fn activity(&mut self, activity: Activity) {
        self.activity = add(self.activity, activity);
    }

    /// Record a model-call latency sample.
    pub fn latency(&mut self, seconds: f64) {
        if seconds.is_finite() && seconds >= 0.0 {
            if self.latencies.len() == MAX_LATENCIES {
                self.latencies.pop_front();
            }
            self.latencies.push_back(seconds);
        }
    }

    /// The `q` quantile (nearest rank) of the recent latencies.
    #[must_use]
    pub fn latency_quantile(&self, q: f64) -> Option<f64> {
        if self.latencies.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = self.latencies.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let rank = ((q.clamp(0.0, 1.0) * sorted.len() as f64).ceil() as usize).max(1);
        sorted.get(rank - 1).copied()
    }

    /// Mean scored reward.
    #[must_use]
    pub fn mean_reward(&self) -> Option<f64> {
        #[allow(clippy::cast_precision_loss)]
        (self.reward_count > 0).then(|| self.reward_sum / self.reward_count as f64)
    }

    /// Append a timeline point; when full, keep every other point across the
    /// whole timeline (halving its resolution evenly).
    pub fn mark(&mut self, point: TimelinePoint) {
        if self.timeline.len() == MAX_TIMELINE {
            let keep: Vec<_> = self
                .timeline
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 2 == 0)
                .map(|(_, p)| *p)
                .collect();
            self.timeline = keep;
        }
        self.timeline.push(point);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewards_bucket_inclusively_and_only_scored_trials_count() {
        let mut tally = Tally::default();
        tally.finished(&Outcome::Passed, Some(1.0), Some("submitted"));
        tally.finished(&Outcome::Failed, Some(0.0), Some("submitted"));
        tally.finished(&Outcome::Failed, Some(0.55), None);
        tally.finished(&Outcome::Infrastructure("x".into()), Some(1.0), None);
        tally.finished(&Outcome::Passed, Some(2.0), None);
        assert_eq!(tally.rewards[9], 1);
        assert_eq!(tally.rewards[0], 1);
        assert_eq!(tally.rewards[5], 1);
        assert_eq!(tally.rewards_out_of_range, 1);
        assert_eq!(tally.reward_count, 4);
        assert_eq!(tally.stops.get("submitted"), Some(&2));
    }

    #[test]
    fn latency_quantiles_use_nearest_rank_and_the_timeline_thins() {
        let mut tally = Tally::default();
        for i in 1..=10 {
            tally.latency(f64::from(i));
        }
        assert_eq!(tally.latency_quantile(0.5), Some(5.0));
        assert_eq!(tally.latency_quantile(0.9), Some(9.0));
        assert_eq!(tally.latency_quantile(1.0), Some(10.0));
        for i in 0..=MAX_TIMELINE {
            #[allow(clippy::cast_precision_loss)]
            tally.mark(TimelinePoint {
                at: i as f64,
                finished: i,
                passed: 0,
                scored: 0,
            });
        }
        assert_eq!(tally.timeline.len(), MAX_TIMELINE / 2 + 1);
        assert_eq!(
            tally.timeline.last().map(|p| p.finished),
            Some(MAX_TIMELINE)
        );
    }
}
