// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Observe original durable closure ACKs for parent evidence selection.
//! This observer delegates every effect to the existing owning journal sink;
//! it never grants runtime, grading, scheduling or recovery authority.

use std::cell::RefCell;
use std::rc::Rc;

use crate::model::wire::step::identity::{
    StepClosureRecord, StepClosureSink, StepPublicationError, StepSealRecord,
};
use crate::model::wire::step::result::ProgramStepWitness;
use crate::model::wire::verifier::RewardDocument;

pub(super) struct ObservedClosures<'a> {
    original: &'a mut dyn StepClosureSink,
    acknowledged: Rc<RefCell<Vec<StepClosureRecord>>>,
}

impl<'a> ObservedClosures<'a> {
    pub(super) fn new(
        original: &'a mut dyn StepClosureSink,
        acknowledged: Rc<RefCell<Vec<StepClosureRecord>>>,
    ) -> Self {
        Self {
            original,
            acknowledged,
        }
    }
}

#[async_trait::async_trait(?Send)]
impl StepClosureSink for ObservedClosures<'_> {
    async fn publish_seal(&mut self, seal: StepSealRecord) -> Result<(), StepPublicationError> {
        self.original.publish_seal(seal).await
    }

    async fn publish_closure(
        &mut self,
        closure: StepClosureRecord,
    ) -> Result<(), StepPublicationError> {
        self.original.publish_closure(closure.clone()).await?;
        self.acknowledged.borrow_mut().push(closure);
        Ok(())
    }
}

pub(super) struct ClosedConstituents {
    pub(super) witnesses: Vec<ProgramStepWitness>,
    pub(super) rewards: Vec<Option<RewardDocument>>,
}

/// Joins descriptive publication bytes to closures already ACKed by the original
/// journal owner. Published-but-unclosed witnesses are not parent constituents.
pub(super) fn retain_closed(
    published: &[ProgramStepWitness],
    rewards: &[Option<RewardDocument>],
    acknowledged: &[StepClosureRecord],
) -> Result<ClosedConstituents, StepPublicationError> {
    if published.len() != rewards.len() {
        return Err(StepPublicationError::NotDurable);
    }
    let mut closed = ClosedConstituents {
        witnesses: Vec::new(),
        rewards: Vec::new(),
    };
    for closure in acknowledged {
        let ordinal = closed.witnesses.len();
        let witness = published
            .get(ordinal)
            .ok_or(StepPublicationError::NotDurable)?;
        let reward = &rewards[ordinal];
        if closure.step.ordinal as usize != ordinal
            || closure.step != witness.step
            || closure.record != witness.record
            || closure.reward
                != reward
                    .as_ref()
                    .and_then(|reward| reward.metrics.get("reward").copied())
        {
            return Err(StepPublicationError::NotDurable);
        }
        closed.witnesses.push(witness.clone());
        closed.rewards.push(reward.clone());
    }
    Ok(closed)
}

#[cfg(test)]
mod tests;
