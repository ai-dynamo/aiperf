// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The repetition board: every planned repetition's latest status, in plan order.

use crate::tui::eval::model::{Outcome, TrialRowLocation};

/// One trial's latest status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RepetitionStatus {
    /// Not admitted yet.
    Pending,
    /// A trial is executing.
    Active,
    /// Finished, awaiting a journaled retry.
    Retrying,
    /// The latest trial's terminal classification.
    Done(Outcome),
    /// Never ran (its profile aborted, or the journal closed first).
    NotRun,
}

/// One planned repetition.
#[derive(Clone, Debug, PartialEq)]
pub struct RepetitionSlot {
    /// Latest status.
    pub status: RepetitionStatus,
    /// Trials started so far.
    pub trials: u32,
    /// The latest scored reward.
    pub reward: Option<f64>,
}

impl Default for RepetitionSlot {
    fn default() -> Self {
        Self {
            status: RepetitionStatus::Pending,
            trials: 0,
            reward: None,
        }
    }
}

/// Every trial's status.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RepetitionBoard {
    /// Slots in plan order.
    pub slots: Vec<RepetitionSlot>,
}

impl RepetitionBoard {
    /// `count` pending trials.
    #[must_use]
    pub fn new(count: usize) -> Self {
        Self {
            slots: vec![RepetitionSlot::default(); count],
        }
    }

    /// A trial started.
    pub fn started(&mut self, at: TrialRowLocation) {
        if let Some(slot) = self.slots.get_mut(at.repetition_row_index) {
            slot.status = RepetitionStatus::Active;
            slot.trials = slot.trials.max(at.trial_index.saturating_add(1));
        }
    }

    /// A trial finished as `outcome`.
    pub fn finished(&mut self, at: TrialRowLocation, outcome: &Outcome, reward: Option<f64>) {
        if let Some(slot) = self.slots.get_mut(at.repetition_row_index) {
            slot.status = RepetitionStatus::Done(outcome.clone());
            slot.trials = slot.trials.max(at.trial_index.saturating_add(1));
            if outcome.is_scored() {
                slot.reward = reward;
            }
        }
    }

    /// A finished trial will be retried.
    pub fn retrying(&mut self, at: TrialRowLocation) {
        if let Some(slot) = self.slots.get_mut(at.repetition_row_index) {
            slot.status = RepetitionStatus::Retrying;
        }
    }

    /// Repetitions of `profiles` that never started will not run.
    pub fn abort_pending(&mut self, is_aborted: impl Fn(usize) -> bool) {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if is_aborted(index) && matches!(slot.status, RepetitionStatus::Pending) {
                slot.status = RepetitionStatus::NotRun;
            }
        }
    }

    /// The journal closed: anything still open did not run to a terminal.
    pub fn close(&mut self) {
        for slot in &mut self.slots {
            if matches!(
                slot.status,
                RepetitionStatus::Pending | RepetitionStatus::Active | RepetitionStatus::Retrying
            ) {
                slot.status = RepetitionStatus::NotRun;
            }
        }
    }

    /// Trials with a terminal classification.
    #[must_use]
    pub fn finished_count(&self) -> usize {
        self.count(|s| matches!(s, RepetitionStatus::Done(_)))
    }

    /// Trials not yet admitted (including those awaiting a retry).
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.count(|s| matches!(s, RepetitionStatus::Pending | RepetitionStatus::Retrying))
    }

    /// Trials executing now.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.count(|s| matches!(s, RepetitionStatus::Active))
    }

    /// Trials that will never run.
    #[must_use]
    pub fn not_run_count(&self) -> usize {
        self.count(|s| matches!(s, RepetitionStatus::NotRun))
    }

    /// Trials whose latest terminal satisfies `predicate`.
    #[must_use]
    pub fn outcome_count(&self, predicate: impl Fn(&Outcome) -> bool) -> usize {
        self.count(|s| matches!(s, RepetitionStatus::Done(o) if predicate(o)))
    }

    fn count(&self, predicate: impl Fn(&RepetitionStatus) -> bool) -> usize {
        self.slots.iter().filter(|s| predicate(&s.status)).count()
    }

    /// Fraction of trials with a terminal or that will never run.
    #[must_use]
    pub fn fraction(&self) -> f64 {
        if self.slots.is_empty() {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let settled = (self.finished_count() + self.not_run_count()) as f64;
        #[allow(clippy::cast_precision_loss)]
        let total = self.slots.len() as f64;
        settled / total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn at(repetition_row_index: usize, trial_index: u32) -> TrialRowLocation {
        TrialRowLocation {
            repetition_row_index,
            trial_index,
        }
    }

    #[test]
    fn trial_ordinals_and_counts_do_not_truncate_above_u8() {
        let mut board = RepetitionBoard::new(1);
        board.started(at(0, 1000));
        assert_eq!(board.slots[0].trials, 1001);
        board.finished(at(0, 1000), &Outcome::Passed, Some(1.0));
        assert_eq!(board.slots[0].trials, 1001);
        assert_eq!(board.finished_count(), 1);
    }

    #[test]
    fn latest_terminal_wins_and_retries_return_to_pending() {
        let mut board = RepetitionBoard::new(3);
        board.started(at(0, 0));
        board.finished(at(0, 0), &Outcome::Infrastructure("docker".into()), None);
        board.retrying(at(0, 0));
        assert_eq!(board.pending_count(), 3);
        board.started(at(0, 1));
        board.finished(at(0, 1), &Outcome::Passed, Some(1.0));
        board.started(at(1, 0));
        assert_eq!(
            (
                board.finished_count(),
                board.active_count(),
                board.pending_count()
            ),
            (1, 1, 1)
        );
        assert_eq!(board.slots[0].trials, 2);
        assert_eq!(board.slots[0].reward, Some(1.0));
        board.close();
        assert_eq!(board.not_run_count(), 2);
        assert!((board.fraction() - 1.0).abs() < f64::EPSILON);
    }
}
