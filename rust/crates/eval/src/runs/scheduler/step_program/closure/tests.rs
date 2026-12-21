// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closure-port and original journal IO controls, not provider/lifecycle proof.

use super::*;
use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use crate::model::wire::step::identity::{StepClosure, StepKey};
use crate::model::wire::step::result::ProgramAggregate;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::journal::{EvalJournal, read_journal};

fn witness(ordinal: u32) -> ProgramStepWitness {
    let trial = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "m".into(),
            task_id: "task".into(),
            repetition_index: 0,
        },
        trial_index: 0,
    };
    ProgramStepWitness {
        step: StepKey {
            attempt: trial.clone(),
            plan_digest: "a".repeat(64),
            ordinal,
        },
        record: trial
            .directory()
            .join(&format!("verify-{ordinal}/verification.json"))
            .unwrap(),
        sha256: "b".repeat(64),
    }
}

fn reward(value: f64) -> RewardDocument {
    RewardDocument::new([("reward".to_owned(), value)].into()).unwrap()
}

fn closure(witness: &ProgramStepWitness, reward: Option<f64>) -> StepClosureRecord {
    StepClosureRecord::new(
        witness.step.clone(),
        witness.record.clone(),
        reward,
        StepClosure::Closed {},
    )
}

#[test]
fn only_acked_original_witnesses_feed_failed_mean_diagnostics() {
    let published = [witness(0), witness(1)];
    let rewards = [Some(reward(1.0)), Some(reward(9.0))];
    let closed = retain_closed(&published, &rewards, &[closure(&published[0], Some(1.0))]).unwrap();
    assert_eq!(closed.witnesses.len(), 1);
    let mut program = ProgramAggregate {
        schema: "aiperf.eval.program-aggregate/1".into(),
        trial: published[0].step.attempt.clone(),
        plan_digest: "a".repeat(64),
        strategy: "mean".into(),
        required_steps: 2,
        settled: false,
        steps: closed.witnesses,
        reward: None,
        diagnostic_reward: None,
    };
    program.diagnostic_reward = program.select_diagnostic(&closed.rewards).unwrap();
    assert_eq!(program.diagnostic_reward, Some(reward(1.0)));
    assert_eq!(program.select(&closed.rewards).unwrap(), None);
    program.strategy = "final".into();
    program.diagnostic_reward = None;
    assert_eq!(program.select_diagnostic(&closed.rewards).unwrap(), None);
    assert!(
        retain_closed(&published, &rewards, &[])
            .unwrap()
            .rewards
            .is_empty()
    );
}

#[test]
fn closed_absent_results_remain_absent_and_foreign_closures_are_refused() {
    let published = [witness(0), witness(1)];
    let rewards = [Some(reward(1.0)), None];
    let closures = [
        closure(&published[0], Some(1.0)),
        closure(&published[1], None),
    ];
    let closed = retain_closed(&published, &rewards, &closures).unwrap();
    assert_eq!(closed.rewards, rewards);
    let mut foreign = closures[0].clone();
    foreign.step.plan_digest = "c".repeat(64);
    assert!(retain_closed(&published, &rewards, &[foreign]).is_err());
    assert!(retain_closed(&published, &rewards, &[closures[1].clone()]).is_err());
    let mut changed_reward = closures[0].clone();
    changed_reward.reward = Some(0.5);
    assert!(retain_closed(&published, &rewards, &[changed_reward]).is_err());
}

struct JournalSink {
    journal: Rc<RefCell<EvalJournal>>,
    release: Option<tokio::sync::oneshot::Receiver<()>>,
    is_refused: bool,
}

#[async_trait::async_trait(?Send)]
impl StepClosureSink for JournalSink {
    async fn publish_seal(&mut self, seal: StepSealRecord) -> Result<(), StepPublicationError> {
        self.journal
            .borrow_mut()
            .append(EvalJournalEvent::StepSealed { seal })
            .map(|_| ())
            .map_err(|_| StepPublicationError::NotDurable)
    }

    async fn publish_closure(
        &mut self,
        closure: StepClosureRecord,
    ) -> Result<(), StepPublicationError> {
        if let Some(release) = self.release.take() {
            release
                .await
                .map_err(|_| StepPublicationError::NotDurable)?;
        }
        if self.is_refused {
            return Err(StepPublicationError::NotDurable);
        }
        self.journal
            .borrow_mut()
            .append(EvalJournalEvent::StepClosed { closure })
            .map(|_| ())
            .map_err(|_| StepPublicationError::NotDurable)
    }
}

#[tokio::test(flavor = "current_thread")]
async fn observer_waits_for_original_durable_journal_ack_and_retains_refusal() {
    use std::future::Future;
    use std::task::Poll;
    for is_refused in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("journal.jsonl");
        let clock: Rc<dyn aiperf_core::clock::Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let journal = EvalJournal::create(
            &path,
            clock,
            EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: "a".repeat(64),
                comparability_key: "c".repeat(64),
                aiperf: "test".into(),
            },
        )
        .unwrap();
        let (release, held) = tokio::sync::oneshot::channel();
        let mut original = JournalSink {
            journal: Rc::new(RefCell::new(journal)),
            release: Some(held),
            is_refused,
        };
        let acknowledged = Rc::new(RefCell::new(Vec::new()));
        let mut observer = ObservedClosures::new(&mut original, acknowledged.clone());
        let expected = closure(&witness(0), Some(1.0));
        let mut operation = Box::pin(observer.publish_closure(expected.clone()));
        assert!(
            std::future::poll_fn(|cx| Poll::Ready(operation.as_mut().poll(cx)))
                .await
                .is_pending()
        );
        assert!(acknowledged.borrow().is_empty());
        assert_eq!(read_journal(&path).unwrap().len(), 1);
        release.send(()).unwrap();
        let result = operation.await;
        let records = read_journal(&path).unwrap();
        if is_refused {
            assert_eq!(result, Err(StepPublicationError::NotDurable));
            assert!(acknowledged.borrow().is_empty());
            assert_eq!(records.len(), 1);
        } else {
            assert_eq!(result, Ok(()));
            assert_eq!(
                acknowledged.borrow().as_slice(),
                std::slice::from_ref(&expected)
            );
            assert_eq!(records.len(), 2);
            assert_eq!(
                records[1].event,
                EvalJournalEvent::StepClosed { closure: expected }
            );
        }
    }
}
