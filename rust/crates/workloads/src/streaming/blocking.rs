// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, cooperatively cancellable ownership of blocking streaming work.

use std::{
    cell::{Cell, RefCell},
    fmt,
    ops::Deref,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use tokio::{sync::watch, task::JoinHandle};

use super::{
    budget::{BudgetError, BudgetLease, BudgetLimits, StreamingResourceBudget},
    progress::DecodeHorizon,
};

/// Host-classified category of blocking work.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlockingWorkClass {
    /// Network-file or object acquisition.
    Acquisition,
    /// Format or record decoding.
    Decode,
    /// Compression or decompression.
    Compression,
    /// Bounded external sorting.
    ExternalSort,
    /// Durable synchronization such as `fsync`.
    DurableSync,
    /// Immutable index construction.
    IndexBuild,
    /// Final result compaction.
    FinalCompaction,
}

/// Capacity reserved before one blocking closure is enqueued.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockingWorkBudget {
    /// Bytes retained as inputs for the lifetime of the closure.
    pub input_bytes: usize,
    /// Caller-declared retained output allocation reservation.
    pub output_bytes: usize,
}

/// Cooperative cancellation token passed into a blocking closure.
#[derive(Clone, Debug)]
pub struct BlockingCancellation {
    is_cancelled: Arc<AtomicBool>,
}

impl BlockingCancellation {
    /// Return whether shutdown has requested cancellation.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.is_cancelled.load(Ordering::Acquire)
    }

    fn cancel(&self) {
        self.is_cancelled.store(true, Ordering::Release);
    }
}

/// Blocking submission, execution, accounting, or join failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BlockingWorkError {
    /// The executor no longer accepts work.
    SubmissionClosed,
    /// Cooperative cancellation terminated the work.
    Cancelled,
    /// A streaming resource budget could not be acquired or maintained.
    Budget(BudgetError),
    /// The process exhausted the monotonic accepted-job identity space.
    JobIdExhausted,
    /// The blocking task panicked or was cancelled by Tokio.
    Join {
        /// Stable diagnostic from Tokio's join failure.
        message: String,
    },
    /// A worker exited without publishing its typed result.
    MissingResult,
}

impl fmt::Display for BlockingWorkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "streaming blocking-work error: {self:?}")
    }
}

impl std::error::Error for BlockingWorkError {}

impl From<BudgetError> for BlockingWorkError {
    fn from(error: BudgetError) -> Self {
        Self::Budget(error)
    }
}

/// Typed output inseparably retaining its output allocation lease.
#[derive(Debug)]
pub struct BudgetedBlockingOutput<T> {
    value: T,
    _lease: BudgetLease,
    class: BlockingWorkClass,
}

impl<T> BudgetedBlockingOutput<T> {
    /// Return the blocking work category that produced this value.
    #[must_use]
    pub const fn class(&self) -> BlockingWorkClass {
        self.class
    }

    /// Move the typed value out, releasing its output allocation reservation.
    ///
    /// The reservation covers the closure's *allocation* while it runs. A
    /// caller that must keep an owned, non-`Copy` result — a moved descriptor,
    /// a decoded buffer it re-charges against its own budget — cannot reach it
    /// through [`Deref`], so this is the one release-and-move seam. Retained
    /// bytes must be charged to the caller's own lease before the reservation
    /// is dropped here.
    #[must_use]
    pub fn into_inner(self) -> T {
        let Self {
            value,
            _lease,
            class: _,
        } = self;
        drop(_lease);
        value
    }

    /// Consume the wrapper and return the inner value, releasing the budget lease.
    #[must_use]
    pub fn into_value(self) -> T {
        self.into_inner()
    }
}

impl<T> Deref for BudgetedBlockingOutput<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

/// Current bounded blocking-owner resource use and committed progress.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlockingExecutorSnapshot {
    /// Accepted closures not yet joined.
    pub accepted_jobs: usize,
    /// Input bytes retained by accepted or pending submissions.
    pub input_bytes: usize,
    /// Output allocation bytes reserved or retained by live outputs.
    pub output_bytes: usize,
    /// Greatest decode horizon advanced by an authoritative commit or restore.
    pub completed_horizon: Option<DecodeHorizon>,
    /// Whether new submissions may enter budget acquisition.
    pub is_accepting: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct JobId(u64);

struct AcceptedJob {
    id: JobId,
    cancellation: BlockingCancellation,
    reaper: JoinHandle<()>,
    join_status: watch::Receiver<Option<Result<(), BlockingWorkError>>>,
}

struct ExecutorInner {
    is_accepting: Cell<bool>,
    is_shutdown: Cell<bool>,
    next_job_id: Cell<u64>,
    accepted_budget: StreamingResourceBudget,
    input_budget: StreamingResourceBudget,
    output_budget: StreamingResourceBudget,
    jobs: RefCell<Vec<Option<AcceptedJob>>>,
    completed_horizon: RefCell<Option<DecodeHorizon>>,
}

impl Drop for ExecutorInner {
    fn drop(&mut self) {
        self.is_accepting.set(false);
        self.is_shutdown.set(true);
        self.accepted_budget.close();
        self.input_budget.close();
        self.output_budget.close();
        for job in self.jobs.get_mut().iter().flatten() {
            job.cancellation.cancel();
        }
    }
}

/// Worker-local owner of a bounded set of Tokio blocking tasks.
#[derive(Clone)]
pub struct StreamingBlockingExecutor {
    inner: Rc<ExecutorInner>,
}

impl fmt::Debug for StreamingBlockingExecutor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamingBlockingExecutor")
            .field("snapshot", &self.snapshot())
            .finish_non_exhaustive()
    }
}

impl StreamingBlockingExecutor {
    /// Construct a bounded blocking owner for one run.
    ///
    /// # Errors
    ///
    /// Returns [`BlockingWorkError`] when a declared capacity is unrepresentable.
    pub fn new(
        max_accepted_jobs: usize,
        max_input_bytes: usize,
        max_output_bytes: usize,
    ) -> Result<Self, BlockingWorkError> {
        let accepted_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: max_accepted_jobs,
            max_bytes: 1,
        })?;
        let input_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: max_accepted_jobs,
            max_bytes: max_input_bytes,
        })?;
        let output_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: max_accepted_jobs,
            max_bytes: max_output_bytes,
        })?;
        Ok(Self {
            inner: Rc::new(ExecutorInner {
                is_accepting: Cell::new(true),
                is_shutdown: Cell::new(false),
                next_job_id: Cell::new(0),
                accepted_budget,
                input_budget,
                output_budget,
                jobs: RefCell::new(Vec::with_capacity(max_accepted_jobs)),
                completed_horizon: RefCell::new(None),
            }),
        })
    }

    /// Construct the standard test owner.
    ///
    /// # Errors
    ///
    /// Returns [`BlockingWorkError`] when a declared capacity is unrepresentable.
    pub fn for_test(
        max_accepted_jobs: usize,
        max_input_bytes: usize,
        max_output_bytes: usize,
    ) -> Result<Self, BlockingWorkError> {
        Self::new(max_accepted_jobs, max_input_bytes, max_output_bytes)
    }

    /// Run one closure after reserving input, output, and accepted-job capacity.
    pub async fn run<T, F>(
        &self,
        class: BlockingWorkClass,
        budget: BlockingWorkBudget,
        work: F,
    ) -> Result<BudgetedBlockingOutput<T>, BlockingWorkError>
    where
        F: FnOnce(BlockingCancellation) -> Result<T, BlockingWorkError> + Send + 'static,
        T: Send + 'static,
    {
        self.ensure_accepting()?;
        let input_lease = self
            .inner
            .input_budget
            .acquire(1, budget.input_bytes)
            .await?;
        self.ensure_accepting()?;
        let output_lease = self
            .inner
            .output_budget
            .acquire(1, budget.output_bytes)
            .await?;
        self.ensure_accepting()?;
        let accepted_lease = self.inner.accepted_budget.acquire(1, 0).await?;
        self.ensure_accepting()?;

        let next = self.inner.next_job_id.get();
        let next_job_id = next
            .checked_add(1)
            .ok_or(BlockingWorkError::JobIdExhausted)?;
        let id = JobId(next);
        self.inner.next_job_id.set(next_job_id);
        let cancellation = BlockingCancellation {
            is_cancelled: Arc::new(AtomicBool::new(false)),
        };
        let worker_cancellation = cancellation.clone();
        self.reap_completed_jobs()?;
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let handle = tokio::task::spawn_blocking(move || {
            let result = work(worker_cancellation);
            drop(input_lease);
            let result = result.map(|value| (value, output_lease));
            let _ = sender.send(result);
        });
        let (join_sender, join_status) = watch::channel(None);
        // This bounded driver is the lifetime owner of both join authority and
        // accepted capacity, so cancellation of any caller cannot detach work.
        let reaper = tokio::spawn(async move {
            let result = handle.await.map_err(|error| BlockingWorkError::Join {
                message: error.to_string(),
            });
            drop(accepted_lease);
            let _ = join_sender.send(Some(result));
        });

        self.insert_job(id, cancellation, reaper, join_status.clone());
        let received = receiver.await;
        self.join_job(id, join_status).await?;
        let (value, lease) = received.map_err(|_| BlockingWorkError::MissingResult)??;
        Ok(BudgetedBlockingOutput {
            value,
            _lease: lease,
            class,
        })
    }

    /// Stop submission, signal every accepted closure, and join all of them.
    pub async fn cancel_and_join(&self) -> Result<(), BlockingWorkError> {
        self.inner.is_accepting.set(false);
        self.inner.is_shutdown.set(true);
        self.inner.accepted_budget.close();
        self.inner.input_budget.close();
        self.inner.output_budget.close();

        let jobs: Vec<_> = self
            .inner
            .jobs
            .borrow()
            .iter()
            .flatten()
            .map(|job| {
                job.cancellation.cancel();
                (job.id, job.join_status.clone())
            })
            .collect();
        let mut first_error = None;
        for (id, status) in jobs {
            if let Err(error) = self.join_job(id, status).await
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Snapshot current owned capacity and authoritative progress.
    #[must_use]
    pub fn snapshot(&self) -> BlockingExecutorSnapshot {
        BlockingExecutorSnapshot {
            accepted_jobs: self.inner.accepted_budget.snapshot().used_items,
            input_bytes: self.inner.input_budget.snapshot().used_bytes,
            output_bytes: self.inner.output_budget.snapshot().used_bytes,
            completed_horizon: self.inner.completed_horizon.borrow().clone(),
            is_accepting: self.inner.is_accepting.get(),
        }
    }

    fn ensure_accepting(&self) -> Result<(), BlockingWorkError> {
        if self.inner.is_accepting.get() {
            Ok(())
        } else {
            Err(BlockingWorkError::SubmissionClosed)
        }
    }

    fn insert_job(
        &self,
        id: JobId,
        cancellation: BlockingCancellation,
        reaper: JoinHandle<()>,
        join_status: watch::Receiver<Option<Result<(), BlockingWorkError>>>,
    ) {
        let job = AcceptedJob {
            id,
            cancellation,
            reaper,
            join_status,
        };
        let mut jobs = self.inner.jobs.borrow_mut();
        if let Some(slot) = jobs.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(job);
        } else {
            jobs.push(Some(job));
        }
    }

    async fn join_job(
        &self,
        id: JobId,
        mut status: watch::Receiver<Option<Result<(), BlockingWorkError>>>,
    ) -> Result<(), BlockingWorkError> {
        loop {
            if let Some(result) = status.borrow().clone() {
                self.remove_joined_job(id);
                return result;
            }
            status
                .changed()
                .await
                .map_err(|_| BlockingWorkError::MissingResult)?;
        }
    }

    fn remove_joined_job(&self, id: JobId) {
        let mut jobs = self.inner.jobs.borrow_mut();
        if let Some(AcceptedJob { reaper, .. }) = jobs
            .iter_mut()
            .find(|slot| slot.as_ref().is_some_and(|job| job.id == id))
            .and_then(Option::take)
        {
            drop(reaper);
        }
    }

    fn reap_completed_jobs(&self) -> Result<(), BlockingWorkError> {
        let finished: Vec<_> = self
            .inner
            .jobs
            .borrow()
            .iter()
            .flatten()
            .filter_map(|job| {
                job.join_status
                    .borrow()
                    .clone()
                    .map(|result| (job.id, result))
            })
            .collect();
        let mut first_error = None;
        for (id, result) in finished {
            self.remove_joined_job(id);
            if let Err(error) = result
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}
