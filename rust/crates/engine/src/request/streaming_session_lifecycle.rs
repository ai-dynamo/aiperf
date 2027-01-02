// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local ownership of flat streaming transport sessions.

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    rc::Rc,
};

use aiperf_core::request_execution::dispatch::RequestExecutor;
use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;
use {
    aiperf_workloads::streaming::action::ActionExecutionError,
    aiperf_workloads::streaming::action::ActionFailureCode,
    aiperf_workloads::streaming::action::DatasetActionSchema,
    aiperf_workloads::streaming::action::OrderedDatasetAction,
    aiperf_workloads::streaming::action::StreamingActionSubmitter,
    aiperf_workloads::streaming::action::SubmittedAction,
    aiperf_workloads::streaming::budget::BudgetError,
    aiperf_workloads::streaming::budget::BudgetLease,
    aiperf_workloads::streaming::budget::StreamingResourceBudget,
    aiperf_workloads::streaming::identity::StableActionId,
    aiperf_workloads::streaming::identity::StableSessionKey,
    aiperf_workloads::streaming::unit::StateBudgetFailureCode,
};

struct SessionLease {
    last_action: StableActionId,
    active: usize,
    is_closing: bool,
    has_issued: bool,
    _charge: BudgetLease,
}

/// Run-owned flat-session leases over the executor that acquired the connections.
pub struct StreamingSessionLifecycle {
    executor: Rc<dyn RequestExecutor>,
    budget: StreamingResourceBudget,
    sessions: RefCell<BTreeMap<StableSessionKey, SessionLease>>,
    cancellation: CancellationToken,
    is_stopped: Cell<bool>,
    wake: tokio::sync::Notify,
}

impl std::fmt::Debug for StreamingSessionLifecycle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingSessionLifecycle")
            .field("sessions", &self.sessions.borrow().len())
            .finish_non_exhaustive()
    }
}

impl StreamingSessionLifecycle {
    /// Bind the existing state budget and the actual prepared executor.
    pub fn new(executor: Rc<dyn RequestExecutor>, budget: StreamingResourceBudget) -> Rc<Self> {
        Rc::new(Self {
            executor,
            budget,
            sessions: RefCell::new(BTreeMap::new()),
            cancellation: CancellationToken::new(),
            is_stopped: Cell::new(false),
            wake: tokio::sync::Notify::new(),
        })
    }

    pub fn begin(
        self: &Rc<Self>,
        session: StableSessionKey,
        action: StableActionId,
    ) -> Result<StreamingSessionRequest, ActionExecutionError> {
        if self.is_stopped.get() {
            return Err(ActionExecutionError::action(ActionFailureCode::Cancelled));
        }
        let mut sessions = self.sessions.borrow_mut();
        let lease = match sessions.entry(session) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                // Conservative per-entry tree bookkeeping, beyond key/value storage.
                const MAP_ENTRY_OVERHEAD: usize = 32;
                let charge = self
                    .budget
                    .try_acquire(
                        1,
                        std::mem::size_of::<StableSessionKey>()
                            + std::mem::size_of::<SessionLease>()
                            + MAP_ENTRY_OVERHEAD,
                    )
                    .map_err(|error| {
                        let code = match error {
                            BudgetError::CapacityUnavailable
                                if self.budget.snapshot().used_items
                                    >= self.budget.limits().max_items =>
                            {
                                StateBudgetFailureCode::ItemCapacity
                            }
                            BudgetError::CapacityUnavailable
                            | BudgetError::RequestExceedsCapacity => {
                                StateBudgetFailureCode::ByteCapacity
                            }
                            _ => StateBudgetFailureCode::PermanentError,
                        };
                        ActionExecutionError::state_budget(code)
                    })?;
                entry.insert(SessionLease {
                    last_action: action,
                    active: 0,
                    is_closing: false,
                    has_issued: false,
                    _charge: charge,
                })
            }
        };
        if lease.is_closing {
            return Err(ActionExecutionError::action(ActionFailureCode::Cancelled));
        }
        lease.active = lease.active.checked_add(1).ok_or_else(|| {
            ActionExecutionError::state_budget(StateBudgetFailureCode::ItemCapacity)
        })?;
        lease.last_action = action;
        Ok(StreamingSessionRequest {
            owner: self.clone(),
            session,
            cancellation: self.cancellation.child_token(),
            is_issued: Rc::new(Cell::new(false)),
        })
    }

    fn release_if_settled(&self, session: StableSessionKey) {
        let removed = {
            let mut sessions = self.sessions.borrow_mut();
            if sessions
                .get(&session)
                .is_some_and(|lease| lease.is_closing && lease.active == 0)
            {
                sessions.remove(&session)
            } else {
                None
            }
        };
        if let Some(lease) = removed {
            self.executor
                .close_session(&super::streaming_action_binding::hex_identity(
                    session.as_bytes(),
                ));
            drop(lease);
            self.wake.notify_waiters();
        }
    }

    async fn close(&self, session: StableSessionKey, predecessors: &[StableActionId]) {
        // A delayed old close cannot retire a reopened session: its causal
        // predecessor belongs to the old generation, not this lease's last issue.
        let last_action = {
            let mut sessions = self.sessions.borrow_mut();
            let Some(lease) = sessions.get_mut(&session) else {
                return;
            };
            if !predecessors.contains(&lease.last_action) {
                return;
            }
            lease.is_closing = true;
            lease.last_action
        };
        loop {
            let notified = self.wake.notified();
            self.release_if_settled(session);
            if !self
                .sessions
                .borrow()
                .get(&session)
                .is_some_and(|lease| lease.last_action == last_action)
            {
                return;
            }
            notified.await;
        }
    }

    fn stop(&self) {
        self.is_stopped.set(true);
        self.cancellation.cancel();
        let keys: Vec<_> = {
            let mut sessions = self.sessions.borrow_mut();
            for lease in sessions.values_mut() {
                lease.is_closing = true;
            }
            sessions.keys().copied().collect()
        };
        for session in keys {
            self.release_if_settled(session);
        }
    }

    /// Number of retained live session leases, including physically active closes.
    #[must_use]
    pub fn retained_sessions(&self) -> usize {
        self.sessions.borrow().len()
    }
}

/// Physical request ownership; dropping an aborted task returns its live charge.
pub struct StreamingSessionRequest {
    owner: Rc<StreamingSessionLifecycle>,
    session: StableSessionKey,
    pub cancellation: CancellationToken,
    pub is_issued: Rc<Cell<bool>>,
}

impl Drop for StreamingSessionRequest {
    fn drop(&mut self) {
        let never_issued = {
            let mut sessions = self.owner.sessions.borrow_mut();
            if let Some(lease) = sessions.get_mut(&self.session) {
                lease.active = lease.active.saturating_sub(1);
                lease.has_issued |= self.is_issued.get();
                lease.active == 0 && !lease.has_issued
            } else {
                false
            }
        };
        if never_issued {
            // A refused issue acquired no transport state; return only its charge.
            self.owner.sessions.borrow_mut().remove(&self.session);
            self.owner.wake.notify_waiters();
        } else {
            self.owner.release_if_settled(self.session);
            self.owner.wake.notify_waiters();
        }
    }
}

/// All-exit backstop; asynchronous completion additionally joins physical tasks.
pub struct StreamingSessionRunGuard {
    owner: Rc<StreamingSessionLifecycle>,
    scheduler: Rc<aiperf_workloads::timing::scheduler::ClockTaskScheduler>,
    is_joined: bool,
}

impl StreamingSessionRunGuard {
    pub fn new(
        owner: Rc<StreamingSessionLifecycle>,
        scheduler: Rc<aiperf_workloads::timing::scheduler::ClockTaskScheduler>,
    ) -> Self {
        Self {
            owner,
            scheduler,
            is_joined: false,
        }
    }

    pub async fn run(
        &mut self,
        pipeline: crate::request::streaming_pipeline::StreamingPipeline,
        phase: crate::request::streaming_pipeline::StreamingPhaseContext,
    ) -> Result<
        crate::request::streaming_pipeline::StreamingRunOutcome,
        crate::request::streaming_pipeline::StreamingPipelineError,
    > {
        let result = pipeline.run(phase).await;
        // Source/decoder errors bypass pipeline shutdown but must still join.
        self.finish(result.is_err()).await;
        result
    }

    pub async fn finish(&mut self, has_failed: bool) {
        if has_failed {
            self.owner.stop();
            self.scheduler.cancel_all();
        }
        self.scheduler.wait_idle().await;
        self.owner.stop();
        self.is_joined = true;
    }
}

impl Drop for StreamingSessionRunGuard {
    fn drop(&mut self) {
        if !self.is_joined {
            self.owner.stop();
            self.scheduler.cancel_all();
        }
    }
}

pub struct SessionTerminalSubmitter {
    pub inner: Box<dyn StreamingActionSubmitter>,
    pub owner: Rc<StreamingSessionLifecycle>,
}

impl std::fmt::Debug for SessionTerminalSubmitter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionTerminalSubmitter")
            .finish_non_exhaustive()
    }
}

#[async_trait(?Send)]
impl StreamingActionSubmitter for SessionTerminalSubmitter {
    fn accepted_schema(&self) -> DatasetActionSchema {
        self.inner.accepted_schema()
    }

    async fn submit(
        &mut self,
        action: OrderedDatasetAction,
    ) -> Result<SubmittedAction, ActionExecutionError> {
        self.owner
            .close(
                action.action().session_key(),
                action.action().predecessors(),
            )
            .await;
        self.inner.submit(action).await
    }
}
