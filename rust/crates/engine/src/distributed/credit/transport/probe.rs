// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free access to canonical submission custody for credit calibration.

use super::*;
use std::sync::Arc;

/// The actual canonical sequence authority, including ambiguous-send poisoning.
#[derive(Default)]
pub struct CreditSubmission(super::CreditSubmission);

impl CreditSubmission {
    /// Prepare through the production command encoder and sequence authority.
    #[inline]
    pub fn command_batches<'a>(
        &'a mut self,
        group: u32,
        commands: &'a [ControllerCreditCommand],
        budget: EagerBudget,
        max_batch_items: Option<u32>,
    ) -> Result<CommandBatches<'a>, CreditTransportError> {
        self.0
            .command_batches(group, commands, budget, max_batch_items)
            .map(CommandBatches)
    }

    /// Prepare through the production event encoder and sequence authority.
    #[inline]
    pub fn event_batches<'a>(
        &'a mut self,
        group: u32,
        events: &'a [WorkerGroupCreditEvent],
        budget: EagerBudget,
        max_batch_items: Option<u32>,
    ) -> Result<EventBatches<'a>, CreditTransportError> {
        self.0
            .event_batches(group, events, budget, max_batch_items)
            .map(EventBatches)
    }

    /// Commit the actual completed send after every batch has transferred.
    #[inline]
    pub fn submitted(&mut self) {
        self.0.submitted();
    }
}

/// The actual command-production cursor, retaining its exclusive sequence borrow.
pub struct CommandBatches<'a>(super::CommandBatches<'a>);

impl CommandBatches<'_> {
    /// Pull one canonical message and its logical authority weight.
    #[inline]
    pub fn next_batch(&mut self) -> Result<Option<(Vec<u8>, u32)>, CreditTransportError> {
        self.0.next_batch()
    }
}

/// The actual event-production cursor, retaining its exclusive sequence borrow.
pub struct EventBatches<'a>(super::EventBatches<'a>);

impl EventBatches<'_> {
    /// Pull one canonical message and its logical authority weight.
    #[inline]
    pub fn next_batch(&mut self) -> Result<Option<(Vec<u8>, u32)>, CreditTransportError> {
        self.0.next_batch()
    }
}

/// The production FIFO custody slot over a canonical sequence authority.
#[derive(Clone)]
pub struct SubmissionSlot(Arc<flow::SubmissionSlot<CreditSubmission>>);

impl SubmissionSlot {
    /// Construct the actual bounded custody owner without a second allocation.
    #[inline]
    pub fn new(submission: CreditSubmission) -> Self {
        Self(flow::SubmissionSlot::new(submission))
    }

    /// Acquire through the production FIFO ownership transfer.
    #[inline]
    pub async fn acquire(self) -> Result<SubmissionCustody, CreditTransportError> {
        self.0.acquire().await.map(SubmissionCustody)
    }
}

/// Actual exclusive custody, restored to its production slot on drop.
pub struct SubmissionCustody(flow::SubmissionCustody<CreditSubmission>);

impl SubmissionCustody {
    /// Borrow the canonical sequence authority held by this actual custody.
    #[inline]
    pub fn get_mut(&mut self) -> Result<&mut CreditSubmission, CreditTransportError> {
        self.0.get_mut()
    }
}

/// Read-only access to the actual offered producer's sticky failure.
pub trait OfferedFailure {
    /// Observe the same failure that the production event source merges.
    fn submission_failure(&self) -> Option<CreditTransportError>;
}

impl<E> OfferedFailure for offered::OfferedEventSource<E> {
    fn submission_failure(&self) -> Option<CreditTransportError> {
        offered::OfferedEventSource::submission_failure(self)
    }
}

/// Construct the actual offered-load lane without replacing its producer or queues.
pub fn offered_lane<S, E>(
    sink: S,
    source: E,
    members: u32,
) -> (
    impl CreditCommandSink,
    impl CreditEventSource + OfferedFailure,
)
where
    S: CreditCommandSink + Clone + 'static,
    E: CreditEventSource,
{
    offered::lane(sink, source, members)
}
