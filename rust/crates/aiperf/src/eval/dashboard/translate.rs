// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run observations into the TUI's evaluation events.
//!
//! The helpers here are shared by the wire reducer
//! (`super::wire`), which is the dashboard's production event source. The
//! private [`Translator`] is test-only: it is the equivalence oracle the wire
//! path is checked against, and no production path constructs it.

use crate::tui::eval::model::{Outcome, Stage};
use aiperf_eval::model::report::classification::TrialClassification;
use aiperf_eval::model::wire::trial::stage::TrialStage;
use serde::Serialize;

// The private translator's own inputs, kept alive only as the wire path's
// equivalence oracle.
#[cfg(test)]
use std::collections::BTreeMap;

#[cfg(test)]
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
#[cfg(test)]
use aiperf_eval::model::wire::trial::identity::TrialKey;

#[cfg(test)]
use aiperf_eval::model::wire::journal::EvalJournalEvent;
#[cfg(test)]
use aiperf_eval::model::wire::retry::RetryCause;
#[cfg(test)]
use aiperf_eval::runs::journal::EvalJournalRecord;

#[cfg(test)]
use aiperf_eval::runs::scheduler::live::{ModelCallObservation, TrialBudgetObservation};

#[cfg(test)]
use aiperf_eval::runs::scheduler::progress::ProgressState;

#[cfg(test)]
use crate::tui::eval::model::{
    Activity, Budget, EvalEvent, EvalPlan, RepetitionPlanRow, Retry, TrialEnd, TrialRowLocation,
    TrialStart,
};

/// A compact label for a serialized enum: a unit variant's name, or a struct
/// variant's name with its single string field (`limit_reached(model_calls)`).
pub(crate) fn label(value: &impl Serialize) -> String {
    use serde_json::Value;
    fn text(value: &Value) -> Option<String> {
        match value {
            Value::String(text) => Some(text.clone()),
            Value::Object(map) => {
                // Internally tagged (`{"kind": "...", ...}`) or externally
                // tagged (`{"variant": {...}}`).
                let (name, rest): (String, Vec<&Value>) = match map.get("kind") {
                    Some(Value::String(kind)) => (
                        kind.clone(),
                        map.iter()
                            .filter(|(key, _)| key.as_str() != "kind")
                            .map(|(_, v)| v)
                            .collect(),
                    ),
                    _ if map.len() == 1 => {
                        let (name, inner) = map.iter().next()?;
                        let rest = match inner {
                            Value::Object(fields) => fields.values().collect(),
                            other => vec![other],
                        };
                        (name.clone(), rest)
                    }
                    _ => return None,
                };
                let details: Vec<String> = rest.iter().filter_map(|v| text(v)).collect();
                Some(if details.is_empty() {
                    name
                } else {
                    format!("{name}({})", details.join(", "))
                })
            }
            _ => None,
        }
    }
    serde_json::to_value(value)
        .ok()
        .as_ref()
        .and_then(text)
        .unwrap_or_else(|| "unknown".to_owned())
}

/// The page's outcome for a journal classification.
pub(crate) fn outcome(classification: &TrialClassification) -> Outcome {
    match classification {
        TrialClassification::Scored { passed: true, .. } => Outcome::Passed,
        TrialClassification::Scored { passed: false, .. } => Outcome::Failed,
        TrialClassification::Excluded { reason } => Outcome::Excluded(label(reason)),
        TrialClassification::Unscored { reason } => Outcome::Unscored(label(reason)),
        TrialClassification::InfrastructureFailed { cause, .. } => {
            Outcome::Infrastructure(label(cause))
        }
        TrialClassification::HarnessFault { code } => Outcome::HarnessFault(label(code)),
    }
}

/// The page's stage for a trial stage.
pub(crate) const fn stage(stage: TrialStage) -> Stage {
    match stage {
        TrialStage::Provision => Stage::Provision,
        TrialStage::Agent => Stage::Agent,
        TrialStage::Oracle => Stage::Oracle,
        TrialStage::Freeze => Stage::Freeze,
        TrialStage::Verify => Stage::Verify,
        TrialStage::Teardown => Stage::Teardown,
    }
}

/// Stateful translation of one eval run pass.
///
/// Test-only: it is
/// the **equivalence oracle** the wire reducer is checked against
/// (`super::wire`'s tests), and no production path constructs it. It is
/// removed once the wire path's fixtures stand on their own.
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct Translator {
    trials: BTreeMap<RepetitionKey, usize>,
    profiles: Vec<String>,
    activity: BTreeMap<TrialKey, Activity>,
    state: Option<ProgressState>,
    next_seq: u64,
    is_failed: bool,
}

#[cfg(test)]
impl Translator {
    /// Seed from the pass's plan and its journaled history: the plan, then
    /// every replayed finished trial (a start without a terminal was
    /// interrupted and stays pending; the pass reruns it).
    pub(crate) fn replay(
        &mut self,
        repetitions: &[RepetitionKey],
        concurrency: usize,
        history: &[Vec<EvalJournalRecord>],
        records: &[EvalJournalRecord],
    ) -> Vec<EvalEvent> {
        *self = Self::default();
        for trial in repetitions {
            if !self.profiles.contains(&trial.endpoint_profile_id) {
                self.profiles.push(trial.endpoint_profile_id.clone());
            }
        }
        let specs = repetitions
            .iter()
            .enumerate()
            .map(|(index, trial)| {
                self.trials.insert(trial.clone(), index);
                RepetitionPlanRow {
                    task: trial.task_id.clone(),
                    profile: self.profile_index(&trial.endpoint_profile_id).unwrap_or(0),
                    repetition: trial.repetition_index,
                }
            })
            .collect();
        let mut events = vec![EvalEvent::Plan(EvalPlan {
            profiles: self.profiles.clone(),
            repetitions: specs,
            concurrency,
            is_regrade: !history.is_empty(),
        })];
        let mut state = ProgressState::new(repetitions);
        let mut starts: BTreeMap<TrialKey, bool> = BTreeMap::new();
        let generations = history
            .iter()
            .map(Vec::as_slice)
            .chain(std::iter::once(records));
        for (index, generation) in generations.enumerate() {
            let is_current = index == history.len();
            for (seq, record) in generation.iter().enumerate() {
                if record.seq != seq as u64 || state.apply(&record.event).is_err() {
                    self.is_failed = true;
                    events.push(EvalEvent::Unavailable("journal state mismatch".to_owned()));
                    return events;
                }
                match &record.event {
                    EvalJournalEvent::TrialStarted { key, verify_only } => {
                        starts.insert(key.clone(), *verify_only);
                    }
                    EvalJournalEvent::TrialFinished { key, .. } => {
                        let is_verify_only = starts.remove(key).unwrap_or(false);
                        if let Some(at) = self.at(key) {
                            events.push(EvalEvent::Started(TrialStart {
                                at,
                                is_verify_only,
                                is_replayed: true,
                            }));
                        }
                        events.extend(self.journal(&record.event, true));
                    }
                    // Only the current generation's close is this pass's
                    // state (a re-run of a complete job replays it).
                    EvalJournalEvent::Closed { .. } if is_current => {
                        events.extend(self.journal(&record.event, true));
                    }
                    EvalJournalEvent::Closed { .. } | EvalJournalEvent::Opened { .. } => {}
                    event => events.extend(self.journal(event, true)),
                }
            }
        }
        self.state = Some(state);
        self.next_seq = records.len() as u64;
        events
    }

    /// One durable append, in dense journal order.
    pub(crate) fn appended(&mut self, seq: u64, event: &EvalJournalEvent) -> Vec<EvalEvent> {
        if self.is_failed {
            return Vec::new();
        }
        let is_valid = seq == self.next_seq
            && self
                .state
                .as_mut()
                .is_some_and(|state| state.apply(event).is_ok());
        if !is_valid {
            self.is_failed = true;
            return vec![EvalEvent::Unavailable("journal state mismatch".to_owned())];
        }
        self.next_seq += 1;
        self.journal(event, false)
    }

    fn journal(&mut self, event: &EvalJournalEvent, is_replayed: bool) -> Vec<EvalEvent> {
        match event {
            EvalJournalEvent::Opened { .. }
            | EvalJournalEvent::AgentStageSealed { .. }
            | EvalJournalEvent::StepAgentRecorded { .. }
            | EvalJournalEvent::StepSealed { .. }
            | EvalJournalEvent::StepClosed { .. } => Vec::new(),
            EvalJournalEvent::TrialStarted { key, verify_only } => self
                .at(key)
                .map(|at| {
                    EvalEvent::Started(TrialStart {
                        at,
                        is_verify_only: *verify_only,
                        is_replayed,
                    })
                })
                .into_iter()
                .collect(),
            EvalJournalEvent::TrialFinished {
                key,
                classification,
                reward,
                stop,
                ..
            } => {
                self.activity.remove(key);
                self.at(key)
                    .map(|at| {
                        EvalEvent::Finished(TrialEnd {
                            at,
                            outcome: outcome(classification),
                            reward: *reward,
                            stop: stop.as_ref().map(label),
                            is_replayed,
                        })
                    })
                    .into_iter()
                    .collect()
            }
            EvalJournalEvent::TrialRetry {
                key,
                cause,
                verify_only,
            } => self
                .at(key)
                .map(|at| {
                    EvalEvent::Retry(Retry {
                        at,
                        cause: match cause {
                            RetryCause::Infrastructure { cause } => label(cause),
                            RetryCause::Provider { class } => label(class),
                        },
                        is_verify_only: *verify_only,
                    })
                })
                .into_iter()
                .collect(),
            EvalJournalEvent::ProfileAborted {
                endpoint_profile_id,
                class,
            } => self
                .profile_index(endpoint_profile_id)
                .map(|profile| EvalEvent::ProfileAborted {
                    profile,
                    reason: label(class),
                })
                .into_iter()
                .collect(),
            EvalJournalEvent::Closed { complete } => vec![EvalEvent::Closed {
                is_complete: *complete,
            }],
        }
    }

    /// A live trial entered `trial_stage`.
    pub(crate) fn stage(&self, key: &TrialKey, trial_stage: TrialStage) -> Option<EvalEvent> {
        Some(EvalEvent::Stage(self.at(key)?, stage(trial_stage)))
    }

    /// A live trial's session budgets.
    pub(crate) fn budget(
        &self,
        key: &TrialKey,
        budget: TrialBudgetObservation,
    ) -> Option<EvalEvent> {
        Some(EvalEvent::Budget(
            self.at(key)?,
            Budget {
                model_calls: budget.model_calls,
                wall_s: budget.wall_time.map(|wall| wall.as_secs_f64()),
            },
        ))
    }

    /// A live trial settled a model call: its cumulative activity. Calls
    /// settled before issue (refused, cancelled, projected overflow) never
    /// reached the endpoint and are not counted against the call ceiling.
    pub(crate) fn model_call(
        &mut self,
        key: &TrialKey,
        call: ModelCallObservation,
    ) -> Option<EvalEvent> {
        if !call.is_issued {
            return None;
        }
        let at = self.at(key)?;
        let activity = self.activity.entry(key.clone()).or_default();
        activity.calls = activity.calls.saturating_add(1);
        if call.is_completed {
            activity.input_tokens = activity.input_tokens.saturating_add(call.prompt_tokens);
            activity.output_tokens = activity
                .output_tokens
                .saturating_add(call.completion_tokens);
            if let Some(latency) = call.latency {
                activity.last_latency_s = Some(latency.as_secs_f64());
            }
        } else {
            activity.failed_calls = activity.failed_calls.saturating_add(1);
            // A failed call has no latency; never repeat the previous one as
            // a fresh sample.
            activity.last_latency_s = None;
        }
        Some(EvalEvent::Activity(at, *activity))
    }

    fn at(&self, key: &TrialKey) -> Option<TrialRowLocation> {
        Some(TrialRowLocation {
            repetition_row_index: *self.trials.get(&key.repetition)?,
            trial_index: key.trial_index,
        })
    }

    fn profile_index(&self, profile: &str) -> Option<usize> {
        self.profiles.iter().position(|p| p == profile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::agent::stop::InfrastructureCause;
    use aiperf_eval::model::report::vocabulary::Authority;
    use aiperf_eval::model::wire::trial::identity::RunRelativePath;
    use std::time::Duration;

    fn repetition(task: &str) -> RepetitionKey {
        RepetitionKey {
            endpoint_profile_id: "a".into(),
            task_id: task.into(),
            repetition_index: 0,
        }
    }

    fn key(task: &str, trial: u32) -> TrialKey {
        TrialKey {
            repetition: repetition(task),
            trial_index: trial,
        }
    }

    #[test]
    fn duplicate_members_and_wide_attempts_keep_distinct_dashboard_references() {
        // A repeated authored name yields ordinal-qualified canonical
        // execution ids (`execution_task_ids`); dashboard references key by
        // that id, never a parsed suffix or a separate ordinal field.
        let first = repetition("shared.00000004");
        let second = repetition("shared.00000009");
        let mut translator = Translator::default();
        translator.replay(&[first.clone(), second.clone()], 2, &[], &[]);
        for (index, trial) in [first, second].into_iter().enumerate() {
            assert_eq!(
                translator.at(&TrialKey {
                    repetition: trial,
                    trial_index: 1000
                }),
                Some(TrialRowLocation {
                    repetition_row_index: index,
                    trial_index: 1000
                })
            );
        }
    }

    fn opened(generation: u32) -> EvalJournalEvent {
        EvalJournalEvent::Opened {
            schema: aiperf_eval::model::wire::journal::JOURNAL_SCHEMA.to_owned(),
            generation,
            plan_digest: "d".into(),
            comparability_key: "c".into(),
            aiperf: "t".into(),
        }
    }

    fn finished(task: &str, trial: u32, classification: TrialClassification) -> EvalJournalEvent {
        EvalJournalEvent::TrialFinished {
            key: key(task, trial),
            classification,
            reward: matches!(
                classification,
                TrialClassification::Scored { passed: true, .. }
            )
            .then_some(1.0),
            record: RunRelativePath::new(format!("trials/{task}")).unwrap(),
            trajectory_sha256: None,
            stop: Some(aiperf_core::model::agent::stop::AgentStopReason::Submitted),
            frozen_patch: false,
            session_retire_errors: 0,
        }
    }

    fn record(seq: u64, event: EvalJournalEvent) -> EvalJournalRecord {
        EvalJournalRecord {
            seq,
            at_ns: 0,
            event,
        }
    }

    #[test]
    fn a_pass_translates_journal_and_live_activity_in_order() {
        let trials = [repetition("alpha"), repetition("beta")];
        let mut translator = Translator::default();
        let seeded = translator.replay(&trials, 2, &[], &[record(0, opened(0))]);
        let EvalEvent::Plan(plan) = &seeded[0] else {
            panic!("{seeded:?}")
        };
        assert_eq!(plan.repetitions.len(), 2);
        assert_eq!(plan.profiles, vec!["a".to_owned()]);
        assert!(!plan.is_regrade);

        let started = EvalJournalEvent::TrialStarted {
            key: key("beta", 0),
            verify_only: false,
        };
        assert_eq!(
            translator.appended(1, &started),
            vec![EvalEvent::Started(TrialStart {
                at: TrialRowLocation {
                    repetition_row_index: 1,
                    trial_index: 0
                },
                is_verify_only: false,
                is_replayed: false,
            })]
        );
        assert!(matches!(
            translator.stage(&key("beta", 0), TrialStage::Agent),
            Some(EvalEvent::Stage(_, Stage::Agent))
        ));
        let call = ModelCallObservation {
            is_issued: true,
            is_completed: true,
            latency: Some(Duration::from_millis(1500)),
            time_to_first_token: None,
            prompt_tokens: 100,
            cached_prompt_tokens: 0,
            completion_tokens: 10,
        };
        translator.model_call(&key("beta", 0), call);
        // A call settled before issue is not presented or counted.
        assert!(
            translator
                .model_call(&key("beta", 0), ModelCallObservation::default())
                .is_none()
        );
        let failed = ModelCallObservation {
            is_issued: true,
            ..ModelCallObservation::default()
        };
        let Some(EvalEvent::Activity(_, activity)) = translator.model_call(&key("beta", 0), failed)
        else {
            panic!()
        };
        assert_eq!(
            (activity.calls, activity.failed_calls, activity.input_tokens),
            (2, 1, 100)
        );
        // The failed call has no latency of its own.
        assert_eq!(activity.last_latency_s, None);
        // Unknown trials are not presented.
        assert!(
            translator
                .stage(&key("gamma", 0), TrialStage::Agent)
                .is_none()
        );

        let events = translator.appended(
            2,
            &finished(
                "beta",
                0,
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::TrajectoryStorage,
                    trials: 1,
                },
            ),
        );
        let EvalEvent::Finished(end) = &events[0] else {
            panic!("{events:?}")
        };
        assert_eq!(
            end.outcome,
            Outcome::Infrastructure("trajectory_storage".into())
        );
        assert_eq!(end.stop.as_deref(), Some("submitted"));
        // Out of order: the view stops trusting the stream.
        assert_eq!(
            translator.appended(9, &started),
            vec![EvalEvent::Unavailable("journal state mismatch".into())]
        );
        assert!(translator.appended(10, &started).is_empty());
    }

    #[test]
    fn replay_presents_finished_attempts_and_drops_interrupted_starts() {
        let trials = [repetition("alpha"), repetition("beta")];
        let scored = TrialClassification::Scored {
            passed: true,
            authority: Authority::AiperfVerified,
        };
        let records = [
            record(0, opened(0)),
            record(
                1,
                EvalJournalEvent::TrialStarted {
                    key: key("alpha", 0),
                    verify_only: false,
                },
            ),
            record(
                2,
                EvalJournalEvent::TrialStarted {
                    key: key("beta", 0),
                    verify_only: false,
                },
            ),
            record(3, finished("alpha", 0, scored)),
        ];
        let mut translator = Translator::default();
        let events = translator.replay(&trials, 4, &[], &records);
        let starts: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                EvalEvent::Started(start) => Some(start.at.repetition_row_index),
                _ => None,
            })
            .collect();
        assert_eq!(starts, vec![0], "{events:?}");
        assert!(events.iter().any(|e| matches!(
            e,
            EvalEvent::Finished(TrialEnd {
                outcome: Outcome::Passed,
                is_replayed: true,
                ..
            })
        )));
    }

    #[test]
    fn replay_of_a_closed_generation_closes_the_view() {
        let trials = [repetition("alpha")];
        let scored = TrialClassification::Scored {
            passed: true,
            authority: Authority::AiperfVerified,
        };
        let records = [
            record(0, opened(0)),
            record(
                1,
                EvalJournalEvent::TrialStarted {
                    key: key("alpha", 0),
                    verify_only: false,
                },
            ),
            record(2, finished("alpha", 0, scored)),
            record(3, EvalJournalEvent::Closed { complete: true }),
        ];
        let events = Translator::default().replay(&trials, 1, &[], &records);
        assert_eq!(
            events.last(),
            Some(&EvalEvent::Closed { is_complete: true }),
            "{events:?}"
        );
    }

    #[test]
    fn labels_cover_unit_tagged_and_struct_variants() {
        assert_eq!(
            label(&aiperf_core::model::agent::stop::AgentStopReason::Submitted),
            "submitted"
        );
        assert_eq!(
            label(&RetryCause::Infrastructure {
                cause: InfrastructureCause::TrajectoryStorage
            }),
            "infrastructure(trajectory_storage)"
        );
    }
}
