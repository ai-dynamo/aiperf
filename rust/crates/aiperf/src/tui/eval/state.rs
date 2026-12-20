// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evaluation progress derived from [`EvalEvent`]s: the one source every eval
//! panel reads. It composes independent trackers — the [`board`] of trial
//! statuses, the [`live`] trials, the bounded [`history`], and the
//! [`tally`] of distributions — and owns only the suite lifecycle itself.

pub mod board;
pub mod history;
pub mod live;
pub mod tally;

use std::collections::BTreeSet;

use board::RepetitionBoard;
use history::{FinishedTrial, History};
use live::LiveTrials;
use tally::{Tally, TimelinePoint};

use super::model::{
    Activity, EvalEvent, EvalPlan, ImageProgress, Outcome, PrepPhase, SourcesProgress, TrialEnd,
    TrialStart,
};

/// Finished trials whose duration feeds the ETA (the text presenter's window).
const ETA_WINDOW: usize = 31;

/// Trial seconds before the trials-per-minute rate is shown.
const THROUGHPUT_MIN_ELAPSED_S: f64 = 30.0;

/// Where the evaluation is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lifecycle {
    /// Before the suite plan (preparation steps).
    Preparing,
    /// Scored trials are executing.
    Running,
    /// The journal closed.
    Closed {
        /// Every trial reached a terminal.
        is_complete: bool,
    },
}

/// Evaluation state.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalState {
    /// Who and what is evaluated.
    pub subtitle: Option<String>,
    /// The plan, once known.
    pub plan: EvalPlan,
    /// The step in progress.
    pub phase: Option<PrepPhase>,
    /// Steps that started, in order.
    pub phases_seen: BTreeSet<PrepPhase>,
    /// Source acquisition progress.
    pub sources: Option<SourcesProgress>,
    /// Image preparation progress.
    pub images: Option<ImageProgress>,
    /// Lifecycle.
    pub lifecycle: Lifecycle,
    /// Trial statuses.
    pub board: RepetitionBoard,
    /// Executing trials.
    pub live: LiveTrials,
    /// Finished trials.
    pub history: History,
    /// Distributions.
    pub tally: Tally,
    /// Journaled retry decisions this pass.
    pub retries: usize,
    /// Profiles that stopped admitting work, with why.
    pub aborted: Vec<(usize, String)>,
    /// Admission is paused by the breaker.
    pub is_admission_paused: bool,
    /// Times admission paused.
    pub pauses: usize,
    /// The operator asked to cancel.
    pub is_cancelling: bool,
    /// Presentation stopped trusting its inputs, with why.
    pub unavailable: Option<String>,
    /// Monotonic seconds the session started.
    pub started: f64,
    /// Monotonic seconds the trials started.
    pub trials_started: Option<f64>,
    /// Monotonic seconds the journal closed.
    pub ended: Option<f64>,
}

impl EvalState {
    /// A fresh session at monotonic `mono`.
    #[must_use]
    pub fn new(mono: f64) -> Self {
        Self {
            subtitle: None,
            plan: EvalPlan::default(),
            phase: None,
            phases_seen: BTreeSet::new(),
            sources: None,
            images: None,
            lifecycle: Lifecycle::Preparing,
            board: RepetitionBoard::default(),
            live: LiveTrials::default(),
            history: History::default(),
            tally: Tally::default(),
            retries: 0,
            aborted: Vec::new(),
            is_admission_paused: false,
            pauses: 0,
            is_cancelling: false,
            unavailable: None,
            started: mono,
            trials_started: None,
            ended: None,
        }
    }

    /// Apply one event observed at monotonic `mono`.
    pub fn apply(&mut self, event: EvalEvent, mono: f64) {
        match event {
            EvalEvent::Subtitle(subtitle) => self.subtitle = Some(subtitle),
            EvalEvent::Phase(phase) => self.enter(phase),
            EvalEvent::Sources(progress) => self.sources = Some(progress),
            EvalEvent::Images(progress) => self.images = Some(progress),
            EvalEvent::Plan(plan) => self.plan_ready(plan, mono),
            EvalEvent::Started(start) => self.started(start, mono),
            EvalEvent::Stage(at, stage) => self.live.stage(at, stage, mono),
            EvalEvent::Budget(at, budget) => self.live.budget(at, budget),
            EvalEvent::Activity(at, activity) => self.activity(at, activity),
            EvalEvent::Finished(end) => self.finished(end, mono),
            EvalEvent::Retry(retry) => {
                self.retries += 1;
                self.board.retrying(retry.at);
                self.history.retried(retry.at);
            }
            EvalEvent::ProfileAborted { profile, reason } => {
                self.aborted.push((profile, reason));
                let profiles: Vec<usize> =
                    self.plan.repetitions.iter().map(|t| t.profile).collect();
                self.board.abort_pending(|repetition_row_index| {
                    profiles.get(repetition_row_index) == Some(&profile)
                });
            }
            EvalEvent::AdmissionPaused(is_paused) => {
                if is_paused && !self.is_admission_paused {
                    self.pauses += 1;
                }
                self.is_admission_paused = is_paused;
            }
            EvalEvent::Closed { is_complete } => {
                self.lifecycle = Lifecycle::Closed { is_complete };
                self.board.close();
                self.live.clear();
                self.is_admission_paused = false;
                self.ended = Some(mono);
            }
            EvalEvent::Unavailable(why) => self.unavailable = Some(why),
        }
    }

    fn enter(&mut self, phase: PrepPhase) {
        self.phase = Some(phase);
        self.phases_seen.insert(phase);
    }

    fn plan_ready(&mut self, plan: EvalPlan, mono: f64) {
        self.board = RepetitionBoard::new(plan.repetitions.len());
        self.live = LiveTrials::default();
        self.history = History::default();
        self.tally = Tally::default();
        self.retries = 0;
        self.aborted.clear();
        self.plan = plan;
        self.lifecycle = Lifecycle::Running;
        self.trials_started = Some(mono);
        self.ended = None;
        self.enter(PrepPhase::Trials);
    }

    fn started(&mut self, start: TrialStart, mono: f64) {
        self.board.started(start.at);
        self.live.started(
            start.at,
            start.is_verify_only,
            (!start.is_replayed).then_some(mono),
        );
    }

    fn activity(&mut self, at: super::model::TrialRowLocation, activity: Activity) {
        let previous = self.live.get(at).map(|live| live.activity.calls);
        if let (Some(previous), Some(latency)) = (previous, activity.last_latency_s)
            && activity.calls > previous
        {
            self.tally.latency(latency);
        }
        self.live.activity(at, activity);
    }

    fn finished(&mut self, end: TrialEnd, mono: f64) {
        let live = self.live.finished(end.at);
        let seconds = live
            .as_ref()
            .and_then(|l| l.started)
            .filter(|_| !end.is_replayed)
            .map(|started| (mono - started).max(0.0));
        let activity = live.as_ref().map(|l| l.activity).unwrap_or_default();
        self.board.finished(end.at, &end.outcome, end.reward);
        self.tally
            .finished(&end.outcome, end.reward, end.stop.as_deref());
        self.tally.activity(activity);
        let finished_at = (!end.is_replayed)
            .then(|| self.trials_started.map(|start| (mono - start).max(0.0)))
            .flatten();
        if let Some(at) = finished_at {
            self.tally.mark(TimelinePoint {
                at,
                finished: self.board.finished_count(),
                passed: self.passed(),
                scored: self.scored(),
            });
        }
        self.history.push(FinishedTrial {
            number: 0,
            at: end.at,
            outcome: end.outcome,
            reward: end.reward,
            stop: end.stop,
            seconds,
            finished_at,
            activity,
            is_verify_only: live.is_some_and(|l| l.is_verify_only),
            is_retried: false,
        });
    }

    // ---- derived ------------------------------------------------------------

    /// Trials whose latest terminal passed.
    #[must_use]
    pub fn passed(&self) -> usize {
        self.board.outcome_count(|o| matches!(o, Outcome::Passed))
    }

    /// Trials whose latest terminal is scored.
    #[must_use]
    pub fn scored(&self) -> usize {
        self.board.outcome_count(Outcome::is_scored)
    }

    /// Trials whose latest terminal is unscored.
    #[must_use]
    pub fn unscored(&self) -> usize {
        self.board
            .outcome_count(|o| matches!(o, Outcome::Unscored(_)))
    }

    /// Provisional pass rate over scored and unscored trials (the report's
    /// pass denominator, `|S| + |U|`), so far.
    #[must_use]
    pub fn pass_rate(&self) -> Option<f64> {
        let denominator = self.scored() + self.unscored();
        #[allow(clippy::cast_precision_loss)]
        (denominator > 0).then(|| self.passed() as f64 / denominator as f64)
    }

    /// Per endpoint profile, in plan order: its label, passed trials, and
    /// graded trials (scored and unscored, the pass denominator).
    #[must_use]
    pub fn profile_pass_counts(&self) -> Vec<(&str, usize, usize)> {
        let mut counts = vec![(0, 0); self.plan.profiles.len()];
        for (trial, slot) in self.plan.repetitions.iter().zip(&self.board.slots) {
            if let (Some(count), board::RepetitionStatus::Done(outcome)) =
                (counts.get_mut(trial.profile), &slot.status)
            {
                count.0 += usize::from(matches!(outcome, Outcome::Passed));
                count.1 +=
                    usize::from(outcome.is_scored() || matches!(outcome, Outcome::Unscored(_)));
            }
        }
        self.plan
            .profiles
            .iter()
            .zip(counts)
            .map(|(name, (passed, graded))| (name.as_str(), passed, graded))
            .collect()
    }

    /// Model activity over finished and executing trials.
    #[must_use]
    pub fn activity_total(&self) -> Activity {
        live::add(self.tally.activity, self.live.activity_sum())
    }

    /// Elapsed seconds since the session started (frozen once closed).
    #[must_use]
    pub fn elapsed(&self, mono: f64) -> f64 {
        (self.ended.unwrap_or(mono) - self.started).max(0.0)
    }

    /// Elapsed seconds of the trials step (frozen once closed).
    #[must_use]
    pub fn trials_elapsed(&self, mono: f64) -> Option<f64> {
        self.trials_started
            .map(|start| (self.ended.unwrap_or(mono) - start).max(0.0))
    }

    /// Seconds left at the observed pace: the median of recent trial
    /// durations over the remaining trials, divided by the observed
    /// concurrency. `None` before three live finishes, for a regrade, or
    /// once nothing remains.
    #[must_use]
    pub fn eta(&self) -> Option<f64> {
        if self.plan.is_regrade || self.lifecycle != Lifecycle::Running {
            return None;
        }
        let remaining = self.board.pending_count() + self.board.active_count();
        let mut durations = self.history.recent_durations(ETA_WINDOW);
        if durations.len() < 3 || remaining == 0 {
            return None;
        }
        durations.sort_by(f64::total_cmp);
        let middle = durations.len() / 2;
        let median = if durations.len().is_multiple_of(2) {
            f64::midpoint(durations[middle - 1], durations[middle])
        } else {
            durations[middle]
        };
        let concurrency = self.plan.concurrency.min(self.live.peak).max(1);
        #[allow(clippy::cast_precision_loss)]
        Some(median * remaining as f64 / concurrency as f64)
    }

    /// Finished trials per minute over the trials step.
    #[must_use]
    pub fn throughput_per_minute(&self, mono: f64) -> Option<f64> {
        let elapsed = self.trials_elapsed(mono)?;
        let live_finishes = self.history.live_finishes();
        #[allow(clippy::cast_precision_loss)]
        // Early rates swing wildly on a handful of finishes; wait for a
        // half-minute of trial time.
        (elapsed >= THROUGHPUT_MIN_ELAPSED_S && live_finishes > 0)
            .then(|| live_finishes as f64 * 60.0 / elapsed)
    }

    /// The profile label of the repetition at `repetition_row_index`.
    #[must_use]
    pub fn profile_of(&self, repetition_row_index: usize) -> &str {
        self.plan
            .repetitions
            .get(repetition_row_index)
            .and_then(|t| self.plan.profiles.get(t.profile))
            .map_or("", String::as_str)
    }

    /// The task name of the repetition at `repetition_row_index`.
    #[must_use]
    pub fn task_of(&self, repetition_row_index: usize) -> &str {
        self.plan
            .repetitions
            .get(repetition_row_index)
            .map_or("", |t| t.task.as_str())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tui::eval::model::{RepetitionPlanRow, Retry, Stage, TrialRowLocation};

    /// A plan of `tasks` tasks × `repetitions` over `profiles` profiles.
    pub(crate) fn plan(tasks: usize, repetitions: u32, profiles: usize) -> EvalPlan {
        let mut planned_rows = Vec::new();
        for profile in 0..profiles {
            for task in 0..tasks {
                for repetition in 0..repetitions {
                    planned_rows.push(RepetitionPlanRow {
                        task: format!("task-{task:02}"),
                        profile,
                        repetition,
                    });
                }
            }
        }
        EvalPlan {
            profiles: (0..profiles).map(|p| format!("profile-{p}")).collect(),
            repetitions: planned_rows,
            concurrency: 4,
            is_regrade: false,
        }
    }

    pub(crate) const fn at(repetition_row_index: usize, trial_index: u32) -> TrialRowLocation {
        TrialRowLocation {
            repetition_row_index,
            trial_index,
        }
    }

    pub(crate) fn start(repetition_row_index: usize, trial_index: u32) -> EvalEvent {
        EvalEvent::Started(TrialStart {
            at: at(repetition_row_index, trial_index),
            is_verify_only: false,
            is_replayed: false,
        })
    }

    pub(crate) fn finish(
        repetition_row_index: usize,
        trial_index: u32,
        outcome: Outcome,
    ) -> EvalEvent {
        let reward = match outcome {
            Outcome::Passed => Some(1.0),
            Outcome::Failed => Some(0.0),
            _ => None,
        };
        EvalEvent::Finished(TrialEnd {
            at: at(repetition_row_index, trial_index),
            outcome,
            reward,
            stop: Some("submitted".into()),
            is_replayed: false,
        })
    }

    #[test]
    fn a_suite_runs_to_close_with_retries_eta_and_pass_rate() {
        let mut state = EvalState::new(0.0);
        state.apply(EvalEvent::Phase(PrepPhase::Images), 1.0);
        state.apply(EvalEvent::Plan(plan(5, 1, 1)), 2.0);
        assert_eq!(state.lifecycle, Lifecycle::Running);
        for trial in 0..4 {
            state.apply(start(trial, 0), 2.0);
        }
        state.apply(EvalEvent::Stage(at(0, 0), Stage::Agent), 3.0);
        state.apply(
            EvalEvent::Activity(
                at(0, 0),
                Activity {
                    calls: 3,
                    input_tokens: 300,
                    output_tokens: 30,
                    last_latency_s: Some(1.5),
                    ..Activity::default()
                },
            ),
            4.0,
        );
        state.apply(finish(0, 0, Outcome::Passed), 12.0);
        state.apply(finish(1, 0, Outcome::Failed), 12.0);
        state.apply(finish(2, 0, Outcome::Infrastructure("docker".into())), 14.0);
        state.apply(
            EvalEvent::Retry(Retry {
                at: at(2, 0),
                cause: "docker".into(),
                is_verify_only: false,
            }),
            14.0,
        );
        assert_eq!(state.retries, 1);
        assert!(state.history.rows[2].is_retried);
        // Three live finishes of 10, 10, 12 s; 3 left (1 retrying, 1 pending,
        // 1 active) over min(4, peak 4) = 4 → 10 * 3 / 4.
        assert_eq!(state.eta(), Some(7.5));
        assert_eq!(state.pass_rate(), Some(0.5));
        assert_eq!(state.activity_total().calls, 3);
        assert_eq!(
            state.tally.latencies,
            std::collections::VecDeque::from([1.5])
        );
        state.apply(EvalEvent::Closed { is_complete: false }, 20.0);
        assert_eq!(state.board.not_run_count(), 3);
        assert_eq!(state.elapsed(99.0), 20.0);
        assert!(state.eta().is_none());
        assert_eq!(state.tally.timeline.len(), 3);
    }

    #[test]
    fn an_aborted_profile_marks_its_pending_trials_not_run() {
        let mut state = EvalState::new(0.0);
        state.apply(EvalEvent::Plan(plan(2, 1, 2)), 0.0);
        state.apply(start(0, 0), 0.0);
        state.apply(
            EvalEvent::ProfileAborted {
                profile: 1,
                reason: "auth".into(),
            },
            1.0,
        );
        assert_eq!(state.board.not_run_count(), 2);
        assert_eq!(state.board.pending_count(), 1);
        state.apply(finish(0, 0, Outcome::Passed), 1.5);
        assert_eq!(
            state.profile_pass_counts(),
            vec![("profile-0", 1, 1), ("profile-1", 0, 0)]
        );
        state.apply(EvalEvent::AdmissionPaused(true), 2.0);
        state.apply(EvalEvent::AdmissionPaused(true), 2.0);
        state.apply(EvalEvent::AdmissionPaused(false), 3.0);
        assert_eq!(state.pauses, 1);
        assert!(!state.is_admission_paused);
    }
}
