// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite's [`WorkerPool`]: `current_thread` + `LocalSet` worker threads,
//! each running one trial at a time on its own worker-local services, fed
//! by the scheduler over bounded channels.
//!
//! The scheduler thread is the only thread that admits work. A worker never
//! touches the scheduler's pools: it reports `AgentStageEnded` (the
//! scheduler releases the trial's model permit) and `Finished`, and the
//! scheduler journals and releases the rest. One trial per worker keeps
//! the provider's synchronous Docker calls from stalling another trial's
//! agent loop on the same thread.

use std::any::Any;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::model::report::classification::TrialClassification;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::InfrastructureCause;
use async_trait::async_trait;
use futures::FutureExt as _;
use tokio::sync::{mpsc, oneshot};

use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::identity::TrialKey;

/// What one work item runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrialMode {
    /// Provision → Agent → Freeze → Verify → Teardown.
    Full,
    /// Verify only, on the trial's frozen patch; `verify_generation`
    /// names the verification directory (`verify-<verify_generation>`), an
    /// axis distinct from the journal generation.
    VerifyOnly {
        /// The verification generation (≥ 1).
        verify_generation: u32,
    },
}

/// One admitted execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrialWork {
    /// The trial.
    pub key: TrialKey,
    /// What runs.
    pub mode: TrialMode,
}

/// One execution's terminal, as the worker persisted it.
#[derive(Clone, Debug, PartialEq)]
pub struct TrialReport {
    /// The trial.
    pub key: TrialKey,
    /// The execution's classification.
    pub classification: TrialClassification,
    /// The verified reward, when scored.
    pub reward: Option<f64>,
    /// The persisted execution record.
    pub record: RunRelativePath,
    /// The trial's trajectory digest, when one was written.
    pub trajectory_sha256: Option<String>,
    /// Whether the trial holds a persisted frozen patch (a verify-only
    /// retry is possible).
    pub has_frozen_patch: bool,
    /// Whether the persisted trial document authorizes a verify-only retry
    /// on retained artifact inputs (declared-artifacts authority with
    /// replayable inputs under the run's verify mode). The worker just wrote
    /// the document, so it reports the verdict and the scheduler never
    /// re-reads `trial.json` on its own thread.
    pub retained_artifacts: bool,
    /// Why the agent session stopped, when the agent ran.
    pub stop: Option<AgentStopReason>,
    /// Model calls the session issued.
    pub model_calls: u32,
    /// Session retirement faults the trial's request plane recorded.
    pub session_retire_errors: u64,
    /// Exact resource cleanup failed; retain this execution's reservation and
    /// unfinished journal entry until provider-owned recovery proves release.
    pub cleanup_pending: bool,
}

impl TrialReport {
    /// The terminal of an execution that failed outside the trial
    /// lifecycle (its evidence could not be persisted, or the worker
    /// panicked): a storage infrastructure failure the scheduler retries as
    /// a new trial. Nothing is known about persisted inputs, so the report
    /// claims no verify-only retry authority; the crash-recovery reread of
    /// the trial document covers runs that left no report at all.
    pub fn outside_lifecycle(key: &TrialKey) -> Self {
        Self {
            key: key.clone(),
            classification: TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::TrajectoryStorage,
                trials: 1,
            },
            reward: None,
            record: key.directory(),
            trajectory_sha256: None,
            has_frozen_patch: false,
            retained_artifacts: false,
            stop: None,
            model_calls: 0,
            session_retire_errors: 0,
            cleanup_pending: false,
        }
    }

    /// The terminal of an execution whose verification-generation
    /// publication failed AFTER the trial document and its replayable
    /// inputs were persisted: the report carries the document's
    /// retained-inputs truth (frozen patch, declared-artifacts authority) so
    /// the scheduler's retry decision matches what its crash-recovery reread
    /// would conclude — a verify-only retry instead of rerunning the agent.
    /// `stop` and `cleanup_pending` carry the execution's own verdicts (the
    /// agent stop the persisted document records; whether exact resource
    /// cleanup is still owed), the same as a published terminal's would: the
    /// journal's stop-reason evidence and the capacity-custody decision do
    /// not change because the verification record could not be written.
    pub fn publication_failure(
        key: &TrialKey,
        has_frozen_patch: bool,
        retained_artifacts: bool,
        stop: Option<AgentStopReason>,
        cleanup_pending: bool,
    ) -> Self {
        Self {
            has_frozen_patch,
            retained_artifacts,
            stop,
            cleanup_pending,
            ..Self::outside_lifecycle(key)
        }
    }
}

/// Original replay observations handed to the assigned worker by the journal owner.
/// This worker-local value is not serialized and recreates no runtime or seal authority.
#[derive(Clone, Debug)]
pub struct ProgramReplaySnapshot {
    pub(crate) steps: super::driver::ReplaySteps,
    pub(crate) plan_digest: String,
    pub(crate) is_regrade: bool,
    pub(crate) next_generation: u32,
}

/// What a worker tells the scheduler.
#[derive(Debug)]
pub enum WorkerEvent {
    /// Requests the original journal owner's current pass observations.
    ProgramReplayRequested {
        /// The assigned worker.
        worker: usize,
        /// The original trial, never a new Agent identity.
        key: TrialKey,
        /// Only that worker's current admitted trial may receive observations.
        reply: oneshot::Sender<Option<ProgramReplaySnapshot>>,
    },
    /// A supported-schema boundary refused the trial; never a retryable report.
    Refused {
        /// The reporting worker.
        worker: usize,
        /// The content-free unsupported suite execution category.
        error: super::trial_worker::UnsupportedEvalRunTerminal,
    },
    /// The trial's environment provably opened: emitted at the true
    /// provision boundary (the agent phase begins), never on a provision
    /// failure. The admission breaker's canary verification evidence; the
    /// journal records nothing for it.
    EnvironmentOpened {
        /// The reporting worker.
        worker: usize,
        /// The trial.
        key: TrialKey,
    },
    /// The trial's Agent stage ended (its model permit can be released).
    AgentStageEnded {
        /// The reporting worker.
        worker: usize,
        /// The trial.
        key: TrialKey,
        /// The sealed trajectory's digest when the trial wrote one; the
        /// scheduler journals the agent-stage seal from it.
        trajectory_sha256: Option<String>,
    },
    /// The execution finished and its record is persisted.
    Finished {
        /// The reporting worker.
        worker: usize,
        /// The terminal.
        report: Box<TrialReport>,
    },
    /// Actual step session evidence is durable, independently of any freeze.
    StepAgentRecorded {
        /// The reporting worker.
        worker: usize,
        /// Original step identity.
        step: crate::model::wire::step::identity::StepKey,
        /// Original published session document.
        record: RunRelativePath,
        /// Signalled only after journal sync.
        ack: oneshot::Sender<()>,
    },
    /// One authored step's original seal is ready to journal; the sender is
    /// signalled only after the journal sync makes it durable.
    StepSealed {
        /// The reporting worker.
        worker: usize,
        /// The sealed step record.
        seal: Box<crate::model::wire::step::identity::StepSealRecord>,
        /// Signalled once the journal holds the seal.
        ack: oneshot::Sender<()>,
    },
    /// One authored step's closure is ready to journal; the successor
    /// step's effects wait for the durability signal.
    StepClosed {
        /// The reporting worker.
        worker: usize,
        /// The closed step record.
        closure: Box<crate::model::wire::step::identity::StepClosureRecord>,
        /// Signalled once the journal holds the closure.
        ack: oneshot::Sender<()>,
    },
}

/// A worker's channel back to the scheduler.
#[derive(Clone)]
pub struct WorkerEvents {
    worker: usize,
    sender: mpsc::Sender<WorkerEvent>,
    cancellation: aiperf_workloads::agent::api::cancel::CancelLatch,
}

impl WorkerEvents {
    /// Borrows original replay facts through the existing scheduler channel.
    pub(crate) async fn program_replay(
        &self,
        key: &TrialKey,
    ) -> Result<ProgramReplaySnapshot, crate::model::wire::step::identity::StepPublicationError>
    {
        use crate::model::wire::step::identity::StepPublicationError;
        let (reply, receive) = oneshot::channel();
        self.sender
            .send(WorkerEvent::ProgramReplayRequested {
                worker: self.worker,
                key: key.clone(),
                reply,
            })
            .await
            .map_err(|_| StepPublicationError::NotDurable)?;
        receive
            .await
            .ok()
            .flatten()
            .ok_or(StepPublicationError::NotDurable)
    }

    /// Worker-local cancellation scope shared with its execution envelope.
    pub(crate) fn cancellation(&self) -> &aiperf_workloads::agent::api::cancel::CancelLatch {
        &self.cancellation
    }

    /// Observes the original worker-local cancellation without exposing its firing authority.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub async fn cancelled_for_probe(&self) {
        let _ = self.cancellation().cancelled().await;
    }

    /// Reports that `key`'s environment provably opened (its agent phase
    /// began). A closed scheduler (shutdown) is not an error: the event only
    /// feeds the admission breaker's canary verification.
    pub async fn environment_opened(&self, key: &TrialKey) {
        let _ = self
            .sender
            .send(WorkerEvent::EnvironmentOpened {
                worker: self.worker,
                key: key.clone(),
            })
            .await;
    }

    /// Reports the end of `key`'s Agent stage. A closed scheduler (shutdown)
    /// is not an error: the record is already on disk.
    pub async fn agent_stage_ended(&self, key: &TrialKey, trajectory_sha256: Option<String>) {
        let _ = self
            .sender
            .send(WorkerEvent::AgentStageEnded {
                worker: self.worker,
                key: key.clone(),
                trajectory_sha256,
            })
            .await;
    }

    /// Reports a typed refusal without publishing a finished or retryable trial.
    pub async fn refused(&self, error: super::trial_worker::UnsupportedEvalRunTerminal) {
        let _ = self
            .sender
            .send(WorkerEvent::Refused {
                worker: self.worker,
                error,
            })
            .await;
    }

    /// Journals an actually persisted session without claiming freeze or grading.
    pub(crate) async fn step_agent_recorded(
        &self,
        step: crate::model::wire::step::identity::StepKey,
        record: RunRelativePath,
    ) -> Result<(), crate::model::wire::step::identity::StepPublicationError> {
        use crate::model::wire::step::identity::StepPublicationError;
        let (ack, signalled) = oneshot::channel();
        self.sender
            .send(WorkerEvent::StepAgentRecorded {
                worker: self.worker,
                step,
                record,
                ack,
            })
            .await
            .map_err(|_| StepPublicationError::NotDurable)?;
        signalled
            .await
            .map_err(|_| StepPublicationError::NotDurable)
    }

    /// Publishes one step's original seal through the owning journal and
    /// awaits its durability signal. Unlike the agent-stage seal report this
    /// is never fire-and-forget: a successor step's effects are gated on the
    /// journal holding the predecessor's records.
    pub async fn step_sealed(
        &self,
        seal: crate::model::wire::step::identity::StepSealRecord,
    ) -> Result<(), crate::model::wire::step::identity::StepPublicationError> {
        use crate::model::wire::step::identity::StepPublicationError;
        let (ack, signalled) = oneshot::channel();
        self.sender
            .send(WorkerEvent::StepSealed {
                worker: self.worker,
                seal: Box::new(seal),
                ack,
            })
            .await
            .map_err(|_| StepPublicationError::NotDurable)?;
        signalled
            .await
            .map_err(|_| StepPublicationError::NotDurable)
    }

    /// Publishes one step's closure through the owning journal and awaits
    /// its durability signal; `Ok` admits the successor step.
    pub async fn step_closed(
        &self,
        closure: crate::model::wire::step::identity::StepClosureRecord,
    ) -> Result<(), crate::model::wire::step::identity::StepPublicationError> {
        use crate::model::wire::step::identity::StepPublicationError;
        let (ack, signalled) = oneshot::channel();
        self.sender
            .send(WorkerEvent::StepClosed {
                worker: self.worker,
                closure: Box::new(closure),
                ack,
            })
            .await
            .map_err(|_| StepPublicationError::NotDurable)?;
        signalled
            .await
            .map_err(|_| StepPublicationError::NotDurable)
    }
}

#[async_trait(?Send)]
impl crate::model::wire::step::identity::StepClosureSink for WorkerEvents {
    async fn publish_seal(
        &mut self,
        seal: crate::model::wire::step::identity::StepSealRecord,
    ) -> Result<(), crate::model::wire::step::identity::StepPublicationError> {
        self.step_sealed(seal).await
    }

    async fn publish_closure(
        &mut self,
        closure: crate::model::wire::step::identity::StepClosureRecord,
    ) -> Result<(), crate::model::wire::step::identity::StepPublicationError> {
        self.step_closed(closure).await
    }
}

/// The worker-local executor of trials: built on its own thread, so it may
/// hold `Rc` services (clock, provider, environment factory, reaper).
#[async_trait(?Send)]
pub trait EvalRunWorker {
    /// Runs an execution, retaining its capture publication envelope on
    /// cancellation. `None` leaves an interrupted trial without a terminal.
    async fn execute(&self, work: &TrialWork, events: &WorkerEvents) -> Option<TrialReport>;
    /// Drains the worker's environment backstops (reaper, label sweep)
    /// before the thread exits.
    async fn shutdown(&self);
}

/// Builds a [`EvalRunWorker`] on its worker thread.
pub trait EvalRunWorkerFactory: Send + Sync {
    /// Builds worker `index`'s executor.
    fn build(&self, index: usize) -> Result<Box<dyn EvalRunWorker>, String>;
}

/// The pool's threads and channels.
pub struct WorkerPool {
    work: Vec<Option<mpsc::Sender<TrialWork>>>,
    events: mpsc::Receiver<WorkerEvent>,
    handles: Vec<Option<JoinHandle<()>>>,
    cancel: Vec<Option<oneshot::Sender<()>>>,
    busy: Vec<bool>,
}

/// A worker thread failed to start.
#[derive(Debug, thiserror::Error)]
pub enum WorkerPoolError {
    /// The worker's runtime or executor could not be built.
    #[error("starting eval run worker {index}: {reason}")]
    Start {
        /// The worker.
        index: usize,
        /// Why.
        reason: String,
    },
}

impl WorkerPool {
    /// Spawns `size` workers and waits until each has built its executor.
    pub fn spawn(
        size: usize,
        factory: Arc<dyn EvalRunWorkerFactory>,
    ) -> Result<Self, WorkerPoolError> {
        let (event_sender, events) = mpsc::channel(size.saturating_mul(2).max(1));
        let mut work = Vec::new();
        let mut handles = Vec::new();
        let mut cancel = Vec::new();
        let mut ready = Vec::new();
        let mut busy = Vec::new();
        for result in [
            work.try_reserve_exact(size),
            handles.try_reserve_exact(size),
            cancel.try_reserve_exact(size),
            ready.try_reserve_exact(size),
            busy.try_reserve_exact(size),
        ] {
            result.map_err(|error| WorkerPoolError::Start {
                index: 0,
                reason: format!("allocating worker pool: {error}"),
            })?;
        }
        for index in 0..size {
            let (work_sender, work_receiver) = mpsc::channel::<TrialWork>(1);
            let (cancel_sender, cancel_receiver) = oneshot::channel();
            let (ready_sender, ready_receiver) = std::sync::mpsc::sync_channel(1);
            let factory = factory.clone();
            let event_sender = event_sender.clone();
            let handle = std::thread::Builder::new()
                .name(format!("aiperf-eval-worker-{index}"))
                // The trial drive is a deeply nested orchestration future
                // (step programs, compose/restore and observer chains);
                // debug-profile poll frames outgrow the platform default
                // stack, so the worker gets the same generous budget the
                // repo's other orchestration threads carry.
                .stack_size(16 * 1024 * 1024)
                .spawn(move || {
                    worker_main(
                        index,
                        factory,
                        work_receiver,
                        event_sender,
                        ready_sender,
                        cancel_receiver,
                    );
                })
                .map_err(|error| WorkerPoolError::Start {
                    index,
                    reason: error.to_string(),
                })?;
            work.push(Some(work_sender));
            handles.push(Some(handle));
            cancel.push(Some(cancel_sender));
            ready.push(ready_receiver);
        }
        let mut pool = Self {
            work,
            events,
            handles,
            cancel,
            busy: {
                busy.resize(size, false);
                busy
            },
        };
        for (index, ready) in ready.into_iter().enumerate() {
            match ready.recv() {
                Ok(Ok(())) => {}
                Ok(Err(reason)) => return Err(WorkerPoolError::Start { index, reason }),
                Err(_) => {
                    return Err(WorkerPoolError::Start {
                        index,
                        reason: "the worker thread exited before it was ready".to_owned(),
                    });
                }
            }
        }
        pool.busy.shrink_to_fit();
        tracing::debug!(workers = size, "eval run worker pool ready");
        Ok(pool)
    }

    /// An idle worker, if any.
    pub fn idle_worker(&self) -> Option<usize> {
        self.busy.iter().position(|busy| !busy)
    }

    /// Marks an idle worker busy for a staged admission whose dispatch is
    /// deferred to its batch's journal sync. [`WorkerPool::dispatch`] keeps
    /// the mark.
    pub(crate) fn reserve(&mut self, worker: usize) {
        if let Some(busy) = self.busy.get_mut(worker) {
            *busy = true;
        }
    }

    /// Hands `work` to the idle `worker`.
    pub async fn dispatch(&mut self, worker: usize, work: TrialWork) -> Result<(), String> {
        let Some(sender) = self.work.get(worker).and_then(Option::as_ref) else {
            return Err(format!("eval run worker {worker} is gone"));
        };
        tracing::debug!(trial = %work.key, worker, "dispatching trial to eval run worker");
        sender
            .send(work)
            .await
            .map_err(|_| format!("eval run worker {worker} exited"))?;
        self.busy[worker] = true;
        Ok(())
    }

    /// The next worker event; `None` once every worker has exited.
    pub async fn next_event(&mut self) -> Option<WorkerEvent> {
        let event = self.events.recv().await?;
        if let WorkerEvent::Finished { worker, .. } = &event
            && let Some(busy) = self.busy.get_mut(*worker)
        {
            *busy = false;
        }
        Some(event)
    }

    /// Cancels active executions, closes work channels, and joins the threads.
    /// Each worker cancels active work and publishes retained capture before
    /// draining environment backstops; an interrupted trial emits no terminal.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        // Wake every worker before joining any: closing work channels alone
        // cannot interrupt an execution awaiting a model response.
        for sender in &mut self.cancel {
            if let Some(sender) = sender.take() {
                let _ = sender.send(());
            }
        }
        for sender in &mut self.work {
            sender.take();
        }
        // Closing the channel wakes any blocked sender with an error, so no
        // worker parks on a full channel while it shuts down.
        self.events.close();
        for handle in &mut self.handles {
            if let Some(handle) = handle.take()
                && handle.join().is_err()
            {
                tracing::error!("an eval run worker thread panicked");
            }
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn worker_main(
    index: usize,
    factory: Arc<dyn EvalRunWorkerFactory>,
    mut work: mpsc::Receiver<TrialWork>,
    events: mpsc::Sender<WorkerEvent>,
    ready: std::sync::mpsc::SyncSender<Result<(), String>>,
    mut cancel: oneshot::Receiver<()>,
) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = ready.send(Err(error.to_string()));
            return;
        }
    };
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async move {
        let worker = match factory.build(index) {
            Ok(worker) => worker,
            Err(reason) => {
                let _ = ready.send(Err(reason));
                return;
            }
        };
        if ready.send(Ok(())).is_err() {
            return;
        }
        let handle = WorkerEvents {
            worker: index,
            sender: events.clone(),
            cancellation: aiperf_workloads::agent::api::cancel::CancelLatch::new(),
        };
        loop {
            let item = tokio::select! {
                biased;
                _ = &mut cancel => break,
                item = work.recv() => match item {
                    Some(item) => item,
                    None => break,
                },
            };
            // A panic must not kill the thread silently: the scheduler would
            // wait forever for this trial's `Finished`. Report it as an
            // infrastructure failure (retried) and keep serving.
            // Cancel active work without dropping the capture publication
            // envelope. The worker settles owned HTTP cancellation, publishes
            // retained evidence, then drains environment backstops below.
            let execution = AssertUnwindSafe(worker.execute(&item, &handle)).catch_unwind();
            tokio::pin!(execution);
            let result = tokio::select! {
                biased;
                _ = &mut cancel => {
                    handle.cancellation.fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
                    execution.await
                },
                result = &mut execution => result,
            };
            let report = match result {
                Ok(report) => report,
                Err(payload) => {
                    tracing::error!(
                        trial = %item.key,
                        panic = panic_message(payload.as_ref()),
                        "a suite trial panicked; reporting it as an infrastructure failure"
                    );
                    Some(TrialReport::outside_lifecycle(&item.key))
                }
            };
            if handle.cancellation.source().is_some() {
                break;
            }
            let Some(report) = report else {
                break;
            };
            if events
                .send(WorkerEvent::Finished {
                    worker: index,
                    report: Box::new(report),
                })
                .await
                .is_err()
            {
                break;
            }
        }
        worker.shutdown().await;
    });
}

/// The panic payload's message, when it is a string.
fn panic_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;
    use tokio::sync::oneshot;

    struct PendingFactory {
        started: std::sync::mpsc::SyncSender<()>,
        dropped: std::sync::mpsc::SyncSender<()>,
        release: std::sync::Mutex<Option<oneshot::Receiver<()>>>,
        did_drop: Arc<AtomicBool>,
        did_shutdown: Arc<AtomicBool>,
        refuse: bool,
    }

    struct PendingWorker {
        started: std::sync::mpsc::SyncSender<()>,
        dropped: std::sync::mpsc::SyncSender<()>,
        release: std::cell::RefCell<Option<oneshot::Receiver<()>>>,
        did_drop: Arc<AtomicBool>,
        did_shutdown: Arc<AtomicBool>,
        refuse: bool,
    }

    struct TrialGuard {
        dropped: std::sync::mpsc::SyncSender<()>,
        did_drop: Arc<AtomicBool>,
    }

    impl Drop for TrialGuard {
        fn drop(&mut self) {
            self.did_drop.store(true, Ordering::SeqCst);
            let _ = self.dropped.send(());
        }
    }

    impl EvalRunWorkerFactory for PendingFactory {
        fn build(&self, _: usize) -> Result<Box<dyn EvalRunWorker>, String> {
            Ok(Box::new(PendingWorker {
                started: self.started.clone(),
                dropped: self.dropped.clone(),
                release: std::cell::RefCell::new(self.release.lock().unwrap().take()),
                did_drop: self.did_drop.clone(),
                did_shutdown: self.did_shutdown.clone(),
                refuse: self.refuse,
            }))
        }
    }

    #[async_trait(?Send)]
    impl EvalRunWorker for PendingWorker {
        async fn execute(&self, work: &TrialWork, events: &WorkerEvents) -> Option<TrialReport> {
            let _guard = TrialGuard {
                dropped: self.dropped.clone(),
                did_drop: self.did_drop.clone(),
            };
            self.started.send(()).unwrap();
            let release = self.release.borrow_mut().take().unwrap();
            tokio::select! {
                biased;
                _ = events.cancellation().cancelled() => None,
                _ = release => {
                    if self.refuse {
                        events.refused(super::super::trial_worker::UnsupportedEvalRunTerminal).await;
                        None
                    } else {
                        Some(TrialReport::outside_lifecycle(&work.key))
                    }
                },
            }
        }

        async fn shutdown(&self) {
            assert!(self.did_drop.load(Ordering::SeqCst));
            // Exercise asynchronous cleanup after the execution guard drops.
            tokio::task::yield_now().await;
            self.did_shutdown.store(true, Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn worker_cancel_drops_pending_attempt_before_shutdown_and_join() {
        let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
        let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = oneshot::channel();
        let did_drop = Arc::new(AtomicBool::new(false));
        let did_shutdown = Arc::new(AtomicBool::new(false));
        let factory = Arc::new(PendingFactory {
            started: started_tx,
            dropped: dropped_tx,
            release: std::sync::Mutex::new(Some(release_rx)),
            did_drop: did_drop.clone(),
            did_shutdown: did_shutdown.clone(),
            refuse: false,
        });
        let mut pool = WorkerPool::spawn(1, factory).unwrap();
        let key = TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "endpoint".to_owned(),
                task_id: "pending".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        pool.dispatch(
            0,
            TrialWork {
                key,
                mode: TrialMode::Full,
            },
        )
        .await
        .unwrap();
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let queued = TrialWork {
            key: TrialKey {
                repetition: crate::model::wire::trial::identity::RepetitionKey {
                    endpoint_profile_id: "endpoint".to_owned(),
                    task_id: "queued".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
            mode: TrialMode::Full,
        };
        pool.work[0].as_ref().unwrap().try_send(queued).unwrap();
        let join = std::thread::spawn(move || {
            pool.shutdown_inner();
            assert!(
                pool.events.try_recv().is_err(),
                "cancelled work fabricated a Finished event"
            );
            drop(pool);
        });
        let cancelled = dropped_rx.recv_timeout(Duration::from_secs(2));
        // Release on failure as well, so a failed assertion never strands a thread.
        let _ = release_tx.send(());
        join.join().unwrap();
        assert!(
            cancelled.is_ok(),
            "pool drop waited for the pending trial response"
        );
        assert!(did_shutdown.load(Ordering::SeqCst));
        assert!(
            started_rx.try_recv().is_err(),
            "shutdown admitted queued work"
        );
    }

    #[tokio::test]
    async fn worker_cancel_keeps_normal_completion_report_and_idle_shutdown() {
        let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
        let (dropped_tx, _dropped_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = oneshot::channel();
        let did_drop = Arc::new(AtomicBool::new(false));
        let did_shutdown = Arc::new(AtomicBool::new(false));
        let factory = Arc::new(PendingFactory {
            started: started_tx,
            dropped: dropped_tx,
            release: std::sync::Mutex::new(Some(release_rx)),
            did_drop: did_drop.clone(),
            did_shutdown: did_shutdown.clone(),
            refuse: false,
        });
        let mut pool = WorkerPool::spawn(1, factory).unwrap();
        let key = TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "endpoint".to_owned(),
                task_id: "completed".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let expected = TrialReport::outside_lifecycle(&key);
        pool.dispatch(
            0,
            TrialWork {
                key,
                mode: TrialMode::Full,
            },
        )
        .await
        .unwrap();
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        release_tx.send(()).unwrap();
        let Some(WorkerEvent::Finished { worker, report }) = pool.next_event().await else {
            panic!("normal execution did not finish");
        };
        assert_eq!(worker, 0);
        assert_eq!(*report, expected);
        assert_eq!(pool.idle_worker(), Some(0));
        pool.shutdown();
        assert!(did_shutdown.load(Ordering::SeqCst));
    }

    /// A publication failure after the trial document is durable keeps the
    /// retained-inputs truth on the report (a verify-only retry stays
    /// possible), along with the agent stop and the cleanup verdict the
    /// lifecycle already established; the panic path knows nothing and claims
    /// none.
    #[test]
    fn publication_failure_reports_carry_the_retained_inputs_truth() {
        let key = TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "endpoint".to_owned(),
                task_id: "persisted".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let retained = TrialReport::publication_failure(
            &key,
            true,
            true,
            Some(AgentStopReason::Submitted),
            true,
        );
        assert!(retained.retained_artifacts);
        assert!(retained.has_frozen_patch);
        assert!(matches!(
            retained.classification,
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::TrajectoryStorage,
                ..
            }
        ));
        // The settled agent stop and the uncertain-cleanup verdict ride the
        // report exactly as a finished execution's would: the served mark,
        // the auth streak and the capacity custody all read them.
        assert_eq!(retained.stop, Some(AgentStopReason::Submitted));
        assert!(retained.cleanup_pending);
        let crashed = TrialReport::outside_lifecycle(&key);
        assert!(!crashed.retained_artifacts);
        assert!(!crashed.has_frozen_patch);
        assert_eq!(crashed.stop, None);
        assert!(!crashed.cleanup_pending);
    }

    #[tokio::test]
    async fn worker_terminal_refusal_preserves_event_and_drains_without_finished() {
        let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
        let (dropped_tx, _dropped_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = oneshot::channel();
        let did_drop = Arc::new(AtomicBool::new(false));
        let did_shutdown = Arc::new(AtomicBool::new(false));
        let factory = Arc::new(PendingFactory {
            started: started_tx,
            dropped: dropped_tx,
            release: std::sync::Mutex::new(Some(release_rx)),
            did_drop: did_drop.clone(),
            did_shutdown: did_shutdown.clone(),
            refuse: true,
        });
        let mut pool = WorkerPool::spawn(1, factory).unwrap();
        let key = TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "endpoint".to_owned(),
                task_id: "completed".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        pool.dispatch(
            0,
            TrialWork {
                key,
                mode: TrialMode::Full,
            },
        )
        .await
        .unwrap();
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        release_tx.send(()).unwrap();
        let Some(WorkerEvent::Refused { worker, error }) = pool.next_event().await else {
            panic!("terminal refusal did not reach the scheduler channel");
        };
        assert_eq!(worker, 0);
        assert_eq!(
            error,
            super::super::trial_worker::UnsupportedEvalRunTerminal
        );
        assert_eq!(pool.idle_worker(), None);
        pool.shutdown_inner();
        assert!(
            pool.events.try_recv().is_err(),
            "refusal fabricated a Finished event"
        );
        assert!(did_drop.load(Ordering::SeqCst));
        assert!(did_shutdown.load(Ordering::SeqCst));
    }

    fn step_seal() -> crate::model::wire::step::identity::StepSealRecord {
        use crate::model::wire::artifact_capture::{
            ArtifactCaptureFileIdentity, ArtifactCaptureSeal,
        };
        use crate::model::wire::step::identity::{StepKey, StepSealRecord};
        let file = ArtifactCaptureFileIdentity {
            length: 0,
            sha256: [0; 32],
        };
        StepSealRecord::new(
            StepKey {
                attempt: TrialKey {
                    repetition: crate::model::wire::trial::identity::RepetitionKey {
                        endpoint_profile_id: "p".to_owned(),
                        task_id: "t".to_owned(),
                        repetition_index: 0,
                    },
                    trial_index: 0,
                },
                plan_digest: "p".repeat(64),
                ordinal: 0,
            },
            "setup".to_owned(),
            crate::model::wire::fresh_replay::StepInputSeal {
                artifacts: ArtifactCaptureSeal {
                    version: 1,
                    artifacts: 0,
                    members: 0,
                    descriptor: file.clone(),
                    payloads: file.clone(),
                    names: file,
                },
                fresh_replay: None,
            },
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"verifier"),
        )
    }

    /// A step seal reaches the scheduler and its publisher completes only
    /// after the durability signal; a dropped channel or a dropped signal is
    /// a typed non-durable failure, never a silent admission.
    #[tokio::test]
    async fn step_publication_awaits_the_journal_durability_signal() {
        use crate::model::wire::step::identity::StepPublicationError;
        let (sender, mut receiver) = mpsc::channel(1);
        let events = WorkerEvents {
            worker: 0,
            sender,
            cancellation: aiperf_workloads::agent::api::cancel::CancelLatch::new(),
        };
        let publisher = events.clone();
        let consumer = async {
            let Some(WorkerEvent::StepSealed { seal, ack, .. }) = receiver.recv().await else {
                panic!("expected a step seal event");
            };
            assert_eq!(seal.step.ordinal, 0);
            ack.send(()).unwrap();
        };
        let (published, ()) = tokio::join!(publisher.step_sealed(step_seal()), consumer);
        published.unwrap();
        // A closed scheduler refuses the send: no durability claim.
        let (sender, receiver) = mpsc::channel(1);
        let events = WorkerEvents {
            worker: 0,
            sender,
            cancellation: aiperf_workloads::agent::api::cancel::CancelLatch::new(),
        };
        drop(receiver);
        assert_eq!(
            events.step_sealed(step_seal()).await,
            Err(StepPublicationError::NotDurable)
        );
        // A dropped signal without the journal's mark refuses admission.
        let (sender, mut receiver) = mpsc::channel(1);
        let events = WorkerEvents {
            worker: 0,
            sender,
            cancellation: aiperf_workloads::agent::api::cancel::CancelLatch::new(),
        };
        let publisher = events.clone();
        let consumer = async {
            let Some(WorkerEvent::StepSealed { ack, .. }) = receiver.recv().await else {
                panic!("expected a step seal event");
            };
            drop(ack);
        };
        let (published, ()) = tokio::join!(publisher.step_sealed(step_seal()), consumer);
        assert_eq!(published, Err(StepPublicationError::NotDurable));
    }
}
