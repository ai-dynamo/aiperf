// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native trace-owned operation/report tasks and repeatable cohort barriers.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::rc::Rc;

use futures::FutureExt;
use tokio::sync::Notify;
use uuid::Uuid;
use {
    aiperf_core::request_execution::dispatch::ReportCompletionReceipt,
    aiperf_core::request_execution::dispatch::RequestReportError,
};

#[cfg(test)]
#[path = "report_tasks_tests.rs"]
mod tests;

/// Logical pending payload accounting, not resident memory or an admission cap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphReportBacklog {
    pub pending_reports: usize,
    pub retained_payload_bytes: usize,
    pub high_water_reports: usize,
    pub high_water_payload_bytes: usize,
}

struct Completion {
    uuid: Uuid,
    result: RefCell<Option<Result<ReportCompletionReceipt, RequestReportError>>>,
    changed: Notify,
    operation_done: Cell<bool>,
    operation_acknowledged: Cell<bool>,
    retirement_failure: Rc<RefCell<Option<RequestReportError>>>,
    retained_bytes: Cell<usize>,
    completed_since_reap: Rc<Cell<usize>>,
    backlog: Rc<Cell<GraphReportBacklog>>,
    failure: Rc<RefCell<Option<RequestReportError>>>,
    failed: Rc<Notify>,
}

impl Completion {
    fn finish(&self, result: Result<ReportCompletionReceipt, RequestReportError>) {
        let result = result.and_then(|receipt| {
            if receipt.uuid != self.uuid {
                Err(RequestReportError::InvalidLifecycle)
            } else {
                Ok(receipt)
            }
        });
        if !self.operation_acknowledged.get() {
            self.retirement_failure.borrow_mut().get_or_insert_with(|| {
                result
                    .as_ref()
                    .err()
                    .cloned()
                    .unwrap_or(RequestReportError::InvalidLifecycle)
            });
        }
        if let Err(error) = &result {
            self.failure.borrow_mut().get_or_insert(error.clone());
            self.failed.notify_waiters();
        }
        if self.result.borrow().is_some() {
            self.failure
                .borrow_mut()
                .get_or_insert(RequestReportError::InvalidLifecycle);
            self.failed.notify_waiters();
            *self.result.borrow_mut() = Some(Err(RequestReportError::InvalidLifecycle));
        } else {
            *self.result.borrow_mut() = Some(result);
            self.completed_since_reap
                .set(self.completed_since_reap.get().saturating_add(1));
            let mut backlog = self.backlog.get();
            backlog.pending_reports = backlog.pending_reports.saturating_sub(1);
            backlog.retained_payload_bytes = backlog
                .retained_payload_bytes
                .saturating_sub(self.retained_bytes.replace(0));
            self.backlog.set(backlog);
        }
        self.operation_done.set(true);
        self.changed.notify_waiters();
    }

    fn owner_lost(&self) {
        self.retirement_failure
            .borrow_mut()
            .get_or_insert(RequestReportError::TaskPanicked);
        self.finish(Err(RequestReportError::TaskPanicked));
    }

    async fn wait(&self) -> Result<ReportCompletionReceipt, RequestReportError> {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if let Some(result) = self.result.borrow().clone() {
                return result;
            }
            changed.await;
        }
    }
}

/// One registered request's accounting lease, owned by its native operation task.
pub struct GraphReportRegistration {
    completion: Rc<Completion>,
    owns_registration: bool,
}

impl Clone for GraphReportRegistration {
    fn clone(&self) -> Self {
        Self {
            completion: self.completion.clone(),
            owns_registration: false,
        }
    }
}

impl Drop for GraphReportRegistration {
    fn drop(&mut self) {
        if self.owns_registration && self.completion.result.borrow().is_none() {
            self.completion.owner_lost();
        }
    }
}

impl GraphReportRegistration {
    pub fn operation_finished(&self) {
        self.completion.operation_acknowledged.set(true);
        self.completion.operation_done.set(true);
        self.completion.changed.notify_waiters();
    }

    pub fn set_retained_bytes(&self, bytes: usize) {
        if self.completion.result.borrow().is_some() {
            return;
        }
        let old = self.completion.retained_bytes.replace(bytes);
        let mut backlog = self.completion.backlog.get();
        backlog.retained_payload_bytes = backlog
            .retained_payload_bytes
            .saturating_sub(old)
            .saturating_add(bytes);
        backlog.high_water_payload_bytes = backlog
            .high_water_payload_bytes
            .max(backlog.retained_payload_bytes);
        self.completion.backlog.set(backlog);
    }
}

struct ReportTaskGuard {
    completion: Rc<Completion>,
}

impl Drop for ReportTaskGuard {
    fn drop(&mut self) {
        if self.completion.result.borrow().is_none() {
            self.completion.owner_lost();
        }
    }
}

/// One native graph trace's task custody; this is not a scheduled executor.
#[derive(Default)]
pub struct GraphTraceReports {
    sealed: Cell<bool>,
    identities: RefCell<HashSet<Uuid>>,
    /// Streaming's executor rejects node redeclaration/re-firing, so completed
    /// UUIDs need not duplicate that persistent graph history in this owner.
    reclaim_completed_identities: bool,
    completions: RefCell<Vec<Rc<Completion>>>,
    tasks: RefCell<Vec<tokio::task::JoinHandle<()>>>,
    tasks_changed: Notify,
    joined: Cell<bool>,
    retirement_failure: Rc<RefCell<Option<RequestReportError>>>,
    completed_since_reap: Rc<Cell<usize>>,
    #[cfg(test)]
    reap_sweeps: Cell<usize>,
    backlog: Rc<Cell<GraphReportBacklog>>,
    failure: Rc<RefCell<Option<RequestReportError>>>,
    failed: Rc<Notify>,
    next_terminal: Cell<u64>,
    next_profiling: Cell<u64>,
}

impl GraphTraceReports {
    /// Only for an executor that admits each node id once and forbids re-firing.
    /// Active duplicate registrations still poison the final report barrier;
    /// retired node duplication is rejected by that executor before dispatch.
    #[cfg(feature = "streaming")]
    pub(crate) fn for_single_fire_nodes() -> Self {
        Self {
            reclaim_completed_identities: true,
            ..Self::default()
        }
    }

    /// Identity corruption is a report-integrity failure, not a provider/node
    /// failure that an authored continue policy may absorb. It must keep the
    /// original native finalization barrier (and streaming run) red.
    pub(crate) fn record_identity_failure(&self, error: &anyhow::Error) {
        // Log only the opaque UUID. Authored trace/node strings may carry
        // sensitive labels and are not copied into these diagnostics.
        if let Some(duplicate) =
            error.downcast_ref::<aiperf_core::dispatch::identity::DuplicateCoordinate>()
        {
            tracing::error!(uuid = %duplicate.id, failure_stage = "graph_request_identity",
                "duplicate native graph request identity refused");
        } else {
            tracing::error!(
                failure_stage = "graph_request_identity",
                "native graph request identity generation failed"
            );
        }
        self.latch_identity_failure();
    }

    fn latch_identity_failure(&self) {
        self.failure
            .borrow_mut()
            .get_or_insert(RequestReportError::InvalidLifecycle);
        self.failed.notify_waiters();
    }

    /// Completed task allocations and receipt waiters are not run history.
    /// Existing barrier snapshots keep their own Rc until they finish waiting;
    /// ordinary trace UUID tombstones and the first failure remain authoritative.
    /// A single-fire streaming executor owns retired-node duplication instead.
    fn reap_completed(&self, force: bool) {
        let threshold = self.completions.borrow().len().div_ceil(2).max(1);
        if !force && self.completed_since_reap.get() < threshold {
            return;
        }
        // Each non-forced scan consumes at least half a cohort's completions,
        // amortizing both vector walks instead of rescanning parked work per
        // admission. Forced barriers also consume their accumulated credits.
        self.completed_since_reap.set(0);
        #[cfg(test)]
        self.reap_sweeps.set(self.reap_sweeps.get() + 1);
        let mut removed = false;
        self.tasks.borrow_mut().retain_mut(|task| {
            if !task.is_finished() {
                return true;
            }
            match std::pin::Pin::new(task).now_or_never() {
                Some(result) => {
                    if result.is_err() {
                        self.record_join_failure();
                    }
                    removed = true;
                    false
                }
                None => true,
            }
        });
        if removed {
            self.tasks_changed.notify_waiters();
        }
        self.completions.borrow_mut().retain(|completion| {
            let is_pending = completion.result.borrow().is_none();
            if !is_pending && self.reclaim_completed_identities {
                self.identities.borrow_mut().remove(&completion.uuid);
            }
            is_pending
        });
    }

    /// Register before constructing a cancellable producer future or spawning it.
    pub fn register(&self, uuid: Uuid) -> Result<GraphReportRegistration, RequestReportError> {
        self.reap_completed(false);
        if self.sealed.get() {
            return Err(RequestReportError::InvalidLifecycle);
        }
        if !self.identities.borrow_mut().insert(uuid) {
            tracing::error!(
                %uuid,
                failure_stage = "graph_report_registration",
                "duplicate native graph report identity refused"
            );
            self.latch_identity_failure();
            return Err(RequestReportError::InvalidLifecycle);
        }
        let completion = Rc::new(Completion {
            uuid,
            result: RefCell::new(None),
            changed: Notify::new(),
            operation_done: Cell::new(false),
            operation_acknowledged: Cell::new(false),
            retirement_failure: self.retirement_failure.clone(),
            retained_bytes: Cell::new(0),
            completed_since_reap: self.completed_since_reap.clone(),
            backlog: self.backlog.clone(),
            failure: self.failure.clone(),
            failed: self.failed.clone(),
        });
        self.completions.borrow_mut().push(completion.clone());
        let mut backlog = self.backlog.get();
        backlog.pending_reports = backlog.pending_reports.saturating_add(1);
        backlog.high_water_reports = backlog.high_water_reports.max(backlog.pending_reports);
        self.backlog.set(backlog);
        Ok(GraphReportRegistration {
            completion,
            owns_registration: true,
        })
    }

    pub fn spawn(
        &self,
        mut registration: GraphReportRegistration,
        operation: impl Future<Output = Result<ReportCompletionReceipt, RequestReportError>> + 'static,
    ) {
        let completion = registration.completion.clone();
        let guard = ReportTaskGuard {
            completion: completion.clone(),
        };
        registration.owns_registration = false;
        let task = tokio::task::spawn_local(async move {
            let _guard = guard;
            // The concrete operation retains its pending slot outside its own
            // caught dispatch/completion futures and reconciles original native
            // facts on error. This outer guard only protects task delivery.
            match AssertUnwindSafe(operation).catch_unwind().await {
                Ok(result) => completion.finish(result),
                Err(_) => completion.owner_lost(),
            }
        });
        self.joined.set(false);
        self.tasks.borrow_mut().push(task);
        self.tasks_changed.notify_waiters();
    }

    pub fn reserve_ordinal(&self, profiling: bool) -> Result<u64, RequestReportError> {
        let terminal = self.next_terminal.get();
        let next_terminal = terminal
            .checked_add(1)
            .ok_or(RequestReportError::InvalidLifecycle)?;
        let ordinal = if profiling {
            let ordinal = self.next_profiling.get();
            self.next_profiling.set(
                ordinal
                    .checked_add(1)
                    .ok_or(RequestReportError::InvalidLifecycle)?,
            );
            ordinal
        } else {
            terminal
        };
        self.next_terminal.set(next_terminal);
        Ok(ordinal)
    }

    /// Wait only for original operations, including cancellation cleanup, never
    /// ordinary counts. Called after the graph can no longer admit a node.
    pub async fn finish_operations(&self) {
        let cohort = self.completions.borrow().clone();
        for completion in cohort {
            loop {
                let changed = completion.changed.notified();
                tokio::pin!(changed);
                changed.as_mut().enable();
                if completion.operation_done.get() {
                    break;
                }
                changed.await;
            }
        }
    }

    /// Snapshot the accepted cohort without sealing or consuming its receipts.
    pub async fn finish_reports(&self) -> Result<(), RequestReportError> {
        let cohort = self.completions.borrow().clone();
        let mut failure = self.failure.borrow().clone();
        for completion in cohort {
            if let Err(error) = completion.wait().await {
                failure.get_or_insert(error);
            }
        }
        self.reap_completed(true);
        if failure.is_none() {
            failure = self.failure.borrow().clone();
        }
        failure.map_or(Ok(()), Err)
    }

    /// Call only after all report-producing transport/driver cleanup has run.
    /// Handles remain in this owner if a seal waiter is dropped.
    pub async fn seal_reports(&self) -> Result<(), RequestReportError> {
        self.sealed.set(true);
        let mut result = self.finish_reports().await;
        loop {
            let changed = self.tasks_changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let next = std::future::poll_fn(|cx| {
                let mut tasks = self.tasks.borrow_mut();
                match tasks.last_mut() {
                    Some(task) => std::pin::Pin::new(task).poll(cx).map(Some),
                    None => std::task::Poll::Ready(None),
                }
            });
            tokio::pin!(next);
            let joined = tokio::select! {
                biased;
                joined = &mut next => joined,
                () = &mut changed => continue,
            };
            let Some(joined) = joined else {
                break;
            };
            self.tasks.borrow_mut().pop();
            if joined.is_err() {
                self.record_join_failure();
                if result.is_ok() {
                    result = Err(RequestReportError::TaskPanicked);
                }
            }
            self.tasks_changed.notify_waiters();
        }
        self.joined.set(true);
        result
    }

    fn record_join_failure(&self) {
        self.retirement_failure
            .borrow_mut()
            .get_or_insert(RequestReportError::TaskPanicked);
        self.failure
            .borrow_mut()
            .get_or_insert(RequestReportError::TaskPanicked);
        self.failed.notify_waiters();
    }

    /// Resource acknowledgement after the original operations and task joins,
    /// independently of count, artifact, or delivery success.
    pub fn retirement_result(&self) -> Result<(), RequestReportError> {
        if !self.sealed.get()
            || !self.joined.get()
            || !self.tasks.borrow().is_empty()
            || self.backlog.get().pending_reports != 0
        {
            return Err(RequestReportError::InvalidLifecycle);
        }
        self.retirement_failure.borrow().clone().map_or(Ok(()), Err)
    }

    /// Observe report failure while a streaming pipeline still owns its work.
    #[cfg(any(test, feature = "streaming"))]
    pub async fn wait_failure(&self) -> RequestReportError {
        loop {
            let failed = self.failed.notified();
            tokio::pin!(failed);
            failed.as_mut().enable();
            if let Some(error) = self.failure.borrow().clone() {
                return error;
            }
            failed.await;
        }
    }

    pub fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        match self.identities.try_borrow() {
            Ok(identities) => {
                tracker.table(
                    "graph.runtime.reports.uuid_tombstones",
                    identities.len(),
                    identities.capacity(),
                    std::mem::size_of::<Uuid>(),
                );
                tracker.unknown("graph.runtime.reports.identity_hash_control");
            }
            Err(_) => tracker.unknown("graph.runtime.reports.identities_busy"),
        }
        match self.completions.try_borrow() {
            Ok(completions) => {
                tracker.vector("graph.runtime.reports.pending_completions", &completions);
                for completion in completions.iter() {
                    if tracker.enter_local(completion) {
                        tracker.inline_value(
                            "graph.runtime.reports.completion_owner",
                            completion.as_ref(),
                        );
                    }
                }
            }
            Err(_) => tracker.unknown("graph.runtime.reports.completions_busy"),
        }
        match self.tasks.try_borrow() {
            Ok(tasks) => {
                tracker.vector("graph.runtime.reports.task_handles", &tasks);
                if !tasks.is_empty() {
                    tracker.unknown("graph.runtime.reports.native_task_allocations");
                }
            }
            Err(_) => tracker.unknown("graph.runtime.reports.tasks_busy"),
        }
        if self.backlog.get().pending_reports != 0 {
            // Payloads live inside native task futures, not a walkable second
            // report registry. Logical backlog bytes are not resident bytes.
            tracker.unknown("graph.runtime.reports.pending_task_payloads");
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn backlog(&self) -> GraphReportBacklog {
        self.backlog.get()
    }
}
