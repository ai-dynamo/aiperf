// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Finished trials in completion order, bounded.

use std::collections::VecDeque;

use crate::tui::eval::model::{Activity, Outcome, TrialRowLocation};

/// Finished trials kept for the table; older ones drop and are counted.
pub const MAX_HISTORY: usize = 4096;

/// One finished trial.
#[derive(Clone, Debug, PartialEq)]
pub struct FinishedTrial {
    /// One-based completion number in this pass.
    pub number: usize,
    /// The trial.
    pub at: TrialRowLocation,
    /// Its classification.
    pub outcome: Outcome,
    /// Its reward, when scored.
    pub reward: Option<f64>,
    /// Why the agent stopped.
    pub stop: Option<String>,
    /// Wall seconds from its live start (`None` when replayed).
    pub seconds: Option<f64>,
    /// Elapsed suite seconds when it finished (`None` when replayed).
    pub finished_at: Option<f64>,
    /// Its model activity, when observed live.
    pub activity: Activity,
    /// It reran verification only.
    pub is_verify_only: bool,
    /// A retry followed it.
    pub is_retried: bool,
}

/// Finished trials, oldest first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct History {
    /// Kept trials.
    pub rows: VecDeque<FinishedTrial>,
    /// Trials dropped from the front.
    pub dropped: usize,
    /// Of those, finished live in this pass (not replayed).
    pub dropped_live: usize,
}

impl History {
    /// Append a finished trial, numbering it.
    pub fn push(&mut self, mut row: FinishedTrial) {
        row.number = self.rows.len() + self.dropped + 1;
        if self.rows.len() == MAX_HISTORY
            && let Some(oldest) = self.rows.pop_front()
        {
            self.dropped += 1;
            self.dropped_live += usize::from(oldest.finished_at.is_some());
        }
        self.rows.push_back(row);
    }

    /// Mark the latest finish of `at` as retried.
    pub fn retried(&mut self, at: TrialRowLocation) {
        if let Some(row) = self.rows.iter_mut().rev().find(|row| row.at == at) {
            row.is_retried = true;
        }
    }

    /// Trials that finished live in this pass, kept or dropped.
    #[must_use]
    pub fn live_finishes(&self) -> usize {
        self.rows
            .iter()
            .filter(|row| row.finished_at.is_some())
            .count()
            + self.dropped_live
    }

    /// Live durations of the most recent `count` finishes, newest last.
    #[must_use]
    pub fn recent_durations(&self, count: usize) -> Vec<f64> {
        let mut durations: Vec<f64> = self
            .rows
            .iter()
            .rev()
            .filter_map(|row| row.seconds)
            .take(count)
            .collect();
        durations.reverse();
        durations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(seconds: Option<f64>) -> FinishedTrial {
        FinishedTrial {
            number: 0,
            at: TrialRowLocation {
                repetition_row_index: 0,
                trial_index: 0,
            },
            outcome: Outcome::Passed,
            reward: Some(1.0),
            stop: None,
            seconds,
            finished_at: None,
            activity: Activity::default(),
            is_verify_only: false,
            is_retried: false,
        }
    }

    #[test]
    fn numbering_survives_the_bound_and_durations_skip_replays() {
        let mut history = History::default();
        for i in 0..MAX_HISTORY + 2 {
            #[allow(clippy::cast_precision_loss)]
            history.push(row((i % 2 == 0).then_some(i as f64)));
        }
        assert_eq!(history.dropped, 2);
        // Replayed rows (no live finish time) never count as live finishes.
        assert_eq!((history.dropped_live, history.live_finishes()), (0, 0));
        assert_eq!(history.rows.back().map(|r| r.number), Some(MAX_HISTORY + 2));
        let recent = history.recent_durations(2);
        assert_eq!(recent.len(), 2);
        assert!(recent[0] < recent[1]);
    }
}
