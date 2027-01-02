// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The process-wide tokenize pool that runs client token counts off the
//! worker reactors.
//!
//! A post-response token count is synchronous CPU work proportional to the
//! text counted, and a remote tokenizer blocks on a network round trip. Neither
//! may run on a worker's current-thread reactor: it would stall every other
//! stream that reactor drives, and lazily stamped socket reads would record the
//! stall as server latency on those streams.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

/// Available CPUs per pool thread. Counting is bursty post-response work, not
/// a per-token load, so the pool is a fraction of the CPU budget; too small a
/// pool queues counts and holds each queued record's admission slot.
const CPUS_PER_THREAD: usize = 2;
/// Required work is a causal dependency, so it must not queue behind ordinary
/// report admission. It still gets its own bounded budget: a per-request
/// submission with no admission is unbounded, and an unbounded flood of
/// required jobs starves the report jobs that drain each record processor.
/// The budget is one pool width of running work plus one of queued work.
const REQUIRED_SLOTS_PER_THREAD: usize = 2;

struct TokenizePool {
    workers: rayon::ThreadPool,
    report_slots: Arc<Semaphore>,
    required_slots: Arc<Semaphore>,
}

impl TokenizePool {
    fn new(workers: rayon::ThreadPool) -> Self {
        let threads = workers.current_num_threads();
        let report_slots = Arc::new(Semaphore::new(threads));
        let required_slots = Arc::new(Semaphore::new(
            threads.saturating_mul(REQUIRED_SLOTS_PER_THREAD),
        ));
        Self {
            workers,
            report_slots,
            required_slots,
        }
    }
}

/// The shared pool, or `None` when its threads could not be started. Offload-only
/// callers fail without running work; inline-capable callers retain their fallback.
fn pool() -> Option<&'static TokenizePool> {
    static POOL: OnceLock<Option<TokenizePool>> = OnceLock::new();
    POOL.get_or_init(|| {
        // `available_parallelism` honors the affinity mask and cgroup CPU
        // quota, so a CPU-limited pod does not size the pool from node CPUs.
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        // No upper cap: `available_parallelism / CPUS_PER_THREAD` already sizes
        // the pool to the host's usable CPUs, and a fixed ceiling would
        // under-size it on larger hosts.
        let threads = (cpus / CPUS_PER_THREAD).max(1);
        match rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("aiperf-tokenize-{index}"))
            .build()
        {
            Ok(pool) => Some(TokenizePool::new(pool)),
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "tokenize pool unavailable; offload-only work is rejected and inline-capable callers may fall back"
                );
                None
            }
        }
    })
    .as_ref()
}

/// One pool result, awaitable from a reactor or waited on from a drop guard.
///
/// A record publishes at most one result here, so the mutex is uncontended
/// apart from that single handoff; it is never held across an await.
struct Slot<R> {
    result: Mutex<Option<std::thread::Result<R>>>,
    ready: Condvar,
    notify: Notify,
}

impl<R> Slot<R> {
    fn publish(&self, result: std::thread::Result<R>) {
        *self.result.lock().unwrap_or_else(PoisonError::into_inner) = Some(result);
        self.ready.notify_all();
        // `notify_one` stores a permit when no task is waiting yet, so an
        // awaiter that checks the slot just before this publish still wakes.
        self.notify.notify_one();
    }

    fn is_published(&self) -> bool {
        self.result
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }

    fn wait_blocking(&self) -> std::thread::Result<R> {
        let mut result = self.result.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(result) = result.take() {
                return result;
            }
            result = self
                .ready
                .wait(result)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// A compute failure, independent of any request/provider outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OffloadError {
    /// The pool could not accept this work; no work was run inline.
    #[error("tokenize pool is unavailable")]
    PoolUnavailable,
    /// Owned work panicked on the pool or during its functional fallback.
    #[error("tokenize work panicked")]
    Panicked,
}

/// The result of work handed to the tokenize pool.
pub struct Offloaded<R>(OffloadedState<R>);

enum OffloadedState<R> {
    Ready(R),
    Pending(Arc<Slot<R>>),
}

impl<R: Send + 'static> Offloaded<R> {
    /// Run `work` on the tokenize pool under the required budget, or inline
    /// when the pool is unavailable. Required work is a causal dependency, so
    /// it does not queue behind ordinary report admission; its own budget
    /// bounds how many required jobs may be submitted to the pool at once.
    pub async fn spawn(work: impl FnOnce() -> R + Send + 'static) -> Self {
        Self::spawn_or_inline_on(pool(), work).await
    }

    async fn spawn_or_inline_on(
        pool: Option<&TokenizePool>,
        work: impl FnOnce() -> R + Send + 'static,
    ) -> Self {
        let Some(pool) = pool else {
            return Self::from_ready(work());
        };
        match Self::admit_required(pool).await {
            Some(permit) => Self::spawn_with_permit(pool, permit, work),
            // The required budget is never closed; an unexpected close keeps
            // the documented inline fallback rather than dropping the work.
            None => Self::from_ready(work()),
        }
    }

    /// Submit required owned work without an inline fallback when pool startup
    /// failed. The required budget bounds submitted jobs exactly as report
    /// admission bounds ordinary report work.
    pub async fn spawn_required(
        work: impl FnOnce() -> R + Send + 'static,
    ) -> Result<Self, OffloadError> {
        Self::spawn_required_on(pool(), work).await
    }

    async fn spawn_required_on(
        pool: Option<&TokenizePool>,
        work: impl FnOnce() -> R + Send + 'static,
    ) -> Result<Self, OffloadError> {
        let pool = pool.ok_or(OffloadError::PoolUnavailable)?;
        let permit = Self::admit_required(pool)
            .await
            .ok_or(OffloadError::PoolUnavailable)?;
        Ok(Self::spawn_with_permit(pool, permit, work))
    }

    async fn admit_required(pool: &TokenizePool) -> Option<OwnedSemaphorePermit> {
        pool.required_slots.clone().acquire_owned().await.ok()
    }

    /// Admit ordinary report work before submitting it to the existing pool.
    /// At most pool-width report jobs are submitted/running; pending owned
    /// inputs are not memory-bounded. Required work uses its own larger budget
    /// and never queues behind this gate, but cannot preempt an already
    /// running synchronous function. A submitted job holds its permit until
    /// its closure finishes, even if the result waiter is dropped. An
    /// unavailable pool rejects report work without running it on the reactor.
    pub async fn spawn_report(
        work: impl FnOnce() -> R + Send + 'static,
    ) -> Result<Self, OffloadError> {
        Self::spawn_report_on(pool(), work).await
    }

    async fn spawn_report_on(
        pool: Option<&TokenizePool>,
        work: impl FnOnce() -> R + Send + 'static,
    ) -> Result<Self, OffloadError> {
        let pool = pool.ok_or(OffloadError::PoolUnavailable)?;
        let permit = pool
            .report_slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| OffloadError::PoolUnavailable)?;
        Ok(Self::spawn_with_permit(pool, permit, work))
    }

    fn spawn_with_permit(
        pool: &TokenizePool,
        permit: OwnedSemaphorePermit,
        work: impl FnOnce() -> R + Send + 'static,
    ) -> Self {
        Self::spawn_on(&pool.workers, move || {
            let _permit = permit;
            work()
        })
    }

    fn spawn_on(pool: &rayon::ThreadPool, work: impl FnOnce() -> R + Send + 'static) -> Self {
        let slot = Arc::new(Slot {
            result: Mutex::new(None),
            ready: Condvar::new(),
            notify: Notify::new(),
        });
        let published = slot.clone();
        // Pool threads carry no span of their own; keep the requesting
        // worker's so tokenizer diagnostics stay attributed to it.
        let span = tracing::Span::current();
        pool.spawn(move || {
            let _entered = span.enter();
            // A panic is carried back and resumed where the result is taken,
            // so a tokenizer panic surfaces on the worker that requested the
            // count instead of aborting the process from a pool thread.
            published.publish(catch_unwind(AssertUnwindSafe(work)));
        });
        Self(OffloadedState::Pending(slot))
    }
}

impl<R> Offloaded<R> {
    /// Wrap a result already computed on the caller.
    pub fn from_ready(result: R) -> Self {
        Self(OffloadedState::Ready(result))
    }

    /// Wait without taking the result, yielding the reactor until it exists.
    pub async fn ready(&self) {
        let OffloadedState::Pending(slot) = &self.0 else {
            return;
        };
        while !slot.is_published() {
            slot.notify.notified().await;
        }
    }

    /// Await an owned result without blocking on cancellation or resuming a panic.
    /// Dropping this wait leaves the pool job owning its inputs until completion.
    pub async fn resolve(self) -> Result<R, OffloadError> {
        match self {
            Self(OffloadedState::Ready(result)) => Ok(result),
            Self(OffloadedState::Pending(slot)) => loop {
                let notified = slot.notify.notified();
                let result = slot
                    .result
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                if let Some(result) = result {
                    return result.map_err(|_| OffloadError::Panicked);
                }
                notified.await;
            },
        }
    }

    /// Take the result, blocking the calling thread if the pool has not
    /// published it yet. Callers await [`Self::ready`] first; the blocking
    /// wait is only reached when that await was abandoned.
    pub fn take(self) -> R {
        match self {
            Self(OffloadedState::Ready(result)) => result,
            Self(OffloadedState::Pending(slot)) => match slot.wait_blocking() {
                Ok(result) => result,
                Err(panic) => resume_unwind(panic),
            },
        }
    }
}

/// Count exact continuation text on the shared pool, preserving tokenizer errors.
/// Unlike metric accounting, reply capture also counts empty text and never takes
/// the small-text inline fast path. Required counts use the required budget, so
/// they do not queue behind report admission but cannot flood the pool. If pool
/// threads cannot start, the shared pool's warned fallback runs the count inline
/// on the caller.
pub async fn count_reply_text(
    tokenizer: Arc<dyn crate::model::exchange::TextTokenizer>,
    text: String,
) -> crate::model::exchange::TokenizerResult<usize> {
    let count = Offloaded::spawn(move || tokenizer.count(&text)).await;
    count.ready().await;
    count.take()
}

#[cfg(test)]
use aiperf_test_support::isolation;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::TextTokenizer;
    use crate::tokenizers::ScalarOnlyTokenizer;

    /// Byte-count tokenizer that records which thread encoded each text,
    /// optionally reporting a remote tokenizer's blocking-I/O classification.
    #[derive(Default)]
    struct ThreadRecordingTokenizer {
        threads: std::sync::Mutex<Vec<std::thread::ThreadId>>,
        is_remote: bool,
    }

    impl TextTokenizer for ThreadRecordingTokenizer {
        fn encode(&self, text: &str) -> crate::model::exchange::TokenizerResult<Vec<u32>> {
            self.threads
                .lock()
                .unwrap()
                .push(std::thread::current().id());
            ScalarOnlyTokenizer.encode(text)
        }

        fn has_blocking_io(&self) -> bool {
            self.is_remote
        }

        fn decode(&self, token_ids: &[u32]) -> crate::model::exchange::TokenizerResult<String> {
            ScalarOnlyTokenizer.decode(token_ids)
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "thread-recording"
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn reply_text_count_always_leaves_the_reactor_and_matches_exact_text() {
        let caller = std::thread::current().id();
        for is_remote in [false, true] {
            for text in ["", "hi", "reasoning回答", "  whitespace\n"] {
                let tokenizer = Arc::new(ThreadRecordingTokenizer {
                    is_remote,
                    ..ThreadRecordingTokenizer::default()
                });
                let expected = ScalarOnlyTokenizer.count(text).unwrap();
                assert_eq!(
                    count_reply_text(tokenizer.clone(), text.to_owned())
                        .await
                        .unwrap(),
                    expected
                );
                let threads = tokenizer.threads.lock().unwrap();
                assert_eq!(threads.len(), 1);
                assert_ne!(threads[0], caller);
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn pool_work_runs_off_the_calling_thread() {
        if isolation::ran_in_child(
            concat!(module_path!(), "::pool_work_runs_off_the_calling_thread"),
            &[],
        ) {
            return;
        }
        let caller = std::thread::current().id();
        let offloaded = Offloaded::spawn(|| {
            (
                std::thread::current().id(),
                std::thread::current().name().unwrap().to_owned(),
                rayon::current_num_threads(),
            )
        })
        .await;
        offloaded.ready().await;
        let (worker, name, threads) = offloaded.take();
        assert_ne!(worker, caller);
        assert!(name.starts_with("aiperf-tokenize-"));
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        assert_eq!(threads, (cpus / CPUS_PER_THREAD).max(1));
        let pool = pool().unwrap();
        assert_eq!(pool.report_slots.available_permits(), threads);
        assert_eq!(
            pool.required_slots.available_permits(),
            threads * REQUIRED_SLOTS_PER_THREAD
        );
        let held = pool
            .report_slots
            .clone()
            .acquire_many_owned(u32::try_from(threads).unwrap())
            .await
            .unwrap();
        assert_eq!(
            count_reply_text(Arc::new(ScalarOnlyTokenizer), "required".into())
                .await
                .unwrap(),
            8
        );
        drop(held);
        assert_eq!(pool.report_slots.available_permits(), threads);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn offload_only_startup_failure_does_not_run_work_inline() {
        let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed = called.clone();
        let result = Offloaded::spawn_required_on(None, move || {
            observed.store(true, std::sync::atomic::Ordering::SeqCst);
        })
        .await;
        assert!(matches!(result, Err(OffloadError::PoolUnavailable)));
        assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn required_offload_failure_prevents_work_and_dependent_action() {
        for available in [false, true] {
            let pool = local_pool(1);
            let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let observed = called.clone();
            let caller = std::thread::current().id();
            let mut dependent_action = false;
            let result = async {
                let job = Offloaded::spawn_required_on(available.then_some(&pool), move || {
                    assert_ne!(std::thread::current().id(), caller);
                    observed.store(true, std::sync::atomic::Ordering::SeqCst);
                })
                .await?;
                job.resolve().await?;
                dependent_action = true;
                Ok::<_, OffloadError>(())
            }
            .await;
            if available {
                assert_eq!(result, Ok(()));
                assert!(called.load(std::sync::atomic::Ordering::SeqCst));
                assert!(dependent_action);
            } else {
                assert_eq!(result, Err(OffloadError::PoolUnavailable));
                assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
                assert!(!dependent_action);
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unavailable_pool_preserves_inline_capable_functional_fallback() {
        let caller = std::thread::current().id();
        let offloaded = Offloaded::spawn_or_inline_on(None, move || {
            assert_eq!(std::thread::current().id(), caller);
            7
        })
        .await;
        assert!(matches!(&offloaded.0, OffloadedState::Ready(7)));
        assert_eq!(offloaded.resolve().await, Ok(7));
    }

    fn local_pool(threads: usize) -> TokenizePool {
        TokenizePool::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap(),
        )
    }

    async fn poll_once_pending<F: std::future::Future>(future: std::pin::Pin<&mut F>) {
        let mut future = future;
        std::future::poll_fn(|context| {
            assert!(future.as_mut().poll(context).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn report_admission_bounds_submitted_jobs_not_pending_owned_work() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let pool = local_pool(2);
        let held = pool
            .report_slots
            .clone()
            .acquire_many_owned(2)
            .await
            .unwrap();
        let called = Arc::new(AtomicUsize::new(0));
        let mut pending = Vec::new();
        for index in 0..32 {
            let called = called.clone();
            let mut report = Box::pin(Offloaded::spawn_report_on(Some(&pool), move || {
                called.fetch_add(1, Ordering::SeqCst);
                index
            }));
            poll_once_pending(report.as_mut()).await;
            pending.push(report);
        }
        assert_eq!(called.load(Ordering::SeqCst), 0);
        assert_eq!(pending.len(), 32);
        assert_eq!(
            Offloaded::spawn_on(&pool.workers, || 99).resolve().await,
            Ok(99)
        );
        drop(held);
        for (index, report) in pending.into_iter().enumerate() {
            assert_eq!(report.await.unwrap().resolve().await, Ok(index));
        }
        assert_eq!(called.load(Ordering::SeqCst), 32);
        assert_eq!(pool.report_slots.available_permits(), 2);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn required_admission_bounds_submitted_jobs_not_pending_owned_work() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let pool = local_pool(2);
        let budget = 2 * REQUIRED_SLOTS_PER_THREAD;
        let held = pool
            .required_slots
            .clone()
            .acquire_many_owned(u32::try_from(budget).unwrap())
            .await
            .unwrap();
        let called = Arc::new(AtomicUsize::new(0));
        let mut pending = Vec::new();
        for index in 0..32 {
            let called = called.clone();
            let mut required = Box::pin(Offloaded::spawn_required_on(Some(&pool), move || {
                called.fetch_add(1, Ordering::SeqCst);
                index
            }));
            poll_once_pending(required.as_mut()).await;
            pending.push(required);
        }
        assert_eq!(called.load(Ordering::SeqCst), 0);
        assert_eq!(pending.len(), 32);
        drop(held);
        for (index, required) in pending.into_iter().enumerate() {
            assert_eq!(required.await.unwrap().resolve().await, Ok(index));
        }
        assert_eq!(called.load(Ordering::SeqCst), 32);
        assert_eq!(pool.required_slots.available_permits(), budget);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn required_work_does_not_queue_behind_report_admission() {
        let pool = local_pool(1);
        let held = pool.report_slots.clone().acquire_owned().await.unwrap();
        let mut report = Box::pin(Offloaded::spawn_report_on(Some(&pool), || 1));
        poll_once_pending(report.as_mut()).await;
        // The report gate is exhausted; required work still runs, and it does
        // not consume a report permit.
        assert_eq!(
            Offloaded::spawn_required_on(Some(&pool), || 2)
                .await
                .unwrap()
                .resolve()
                .await,
            Ok(2)
        );
        assert_eq!(pool.report_slots.available_permits(), 0);
        drop(held);
        assert_eq!(report.await.unwrap().resolve().await, Ok(1));
        assert_eq!(pool.report_slots.available_permits(), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn saturated_required_budget_does_not_deadlock_report_or_further_required_work() {
        use std::sync::{Arc, Mutex};

        let pool = local_pool(1);
        let budget = REQUIRED_SLOTS_PER_THREAD;
        let (release, gate) = std::sync::mpsc::channel::<()>();
        let gate = Arc::new(Mutex::new(gate));
        let (entered_tx, mut entered_rx) = tokio::sync::mpsc::unbounded_channel();

        // Fill the required budget with jobs that block inside the pool thread.
        let mut required = Vec::new();
        for index in 0..budget {
            let gate = gate.clone();
            let entered_tx = entered_tx.clone();
            let job = Offloaded::spawn_required_on(Some(&pool), move || {
                entered_tx.send(()).unwrap();
                gate.lock().unwrap().recv().unwrap();
                index
            })
            .await
            .unwrap();
            required.push(job);
        }
        // The pool thread is occupied and the required budget is exhausted.
        entered_rx.recv().await.unwrap();
        assert_eq!(pool.required_slots.available_permits(), 0);

        // A further required job waits for the budget, not for a report permit.
        let mut extra = Box::pin(Offloaded::spawn_required_on(Some(&pool), || 42));
        poll_once_pending(extra.as_mut()).await;

        // Report admission is independent and still available; the submitted
        // job queues behind the blocked pool thread without a deadlock.
        let report = Offloaded::spawn_report_on(Some(&pool), || 7).await.unwrap();
        let mut report_resolve = Box::pin(report.resolve());
        poll_once_pending(report_resolve.as_mut()).await;

        for _ in 0..=budget {
            release.send(()).unwrap();
        }
        for (index, job) in required.into_iter().enumerate() {
            assert_eq!(job.resolve().await, Ok(index));
        }
        assert_eq!(extra.await.unwrap().resolve().await, Ok(42));
        assert_eq!(report_resolve.await, Ok(7));
        assert_eq!(pool.required_slots.available_permits(), budget);
        assert_eq!(pool.report_slots.available_permits(), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropped_waiter_keeps_admission_until_the_submitted_job_finishes() {
        let pool = local_pool(1);
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, gate) = std::sync::mpsc::channel();
        let report = Offloaded::spawn_report_on(Some(&pool), move || {
            entered.send(()).unwrap();
            gate.recv().unwrap();
            7
        })
        .await
        .unwrap();
        let task = tokio::spawn(report.resolve());
        started.await.unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert_eq!(pool.report_slots.available_permits(), 0);
        let mut next = Box::pin(Offloaded::spawn_report_on(Some(&pool), || 9));
        poll_once_pending(next.as_mut()).await;
        release.send(()).unwrap();
        assert_eq!(next.await.unwrap().resolve().await, Ok(9));
        assert_eq!(pool.report_slots.available_permits(), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropping_a_waiting_report_releases_inputs_without_submitting_work() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct Input(Arc<AtomicBool>);
        impl Drop for Input {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let pool = local_pool(1);
        let held = pool.report_slots.clone().acquire_owned().await.unwrap();
        let dropped = Arc::new(AtomicBool::new(false));
        let called = Arc::new(AtomicBool::new(false));
        let input = Input(dropped.clone());
        let observed = called.clone();
        let mut report = Box::pin(Offloaded::spawn_report_on(Some(&pool), move || {
            observed.store(true, Ordering::SeqCst);
            drop(input);
        }));
        poll_once_pending(report.as_mut()).await;
        drop(report);
        assert!(dropped.load(Ordering::SeqCst));
        assert!(!called.load(Ordering::SeqCst));
        drop(held);
        assert_eq!(pool.report_slots.available_permits(), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn report_panics_release_admission_and_unavailable_pool_never_runs_work() {
        let pool = local_pool(1);
        let report = Offloaded::<()>::spawn_report_on(Some(&pool), || panic!("report panic"))
            .await
            .unwrap();
        assert_eq!(report.resolve().await, Err(OffloadError::Panicked));
        assert_eq!(pool.report_slots.available_permits(), 1);
        let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed = called.clone();
        let unavailable = Offloaded::spawn_report_on(None, move || {
            observed.store(true, std::sync::atomic::Ordering::SeqCst);
        })
        .await;
        assert!(matches!(unavailable, Err(OffloadError::PoolUnavailable)));
        assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
        assert!(matches!(
            Offloaded::<()>::spawn_report_on(None, || panic!("must not execute")).await,
            Err(OffloadError::PoolUnavailable)
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn owned_resolution_returns_panics_as_processing_errors() {
        let result = Offloaded::<usize>::spawn_required(|| panic!("owned count panic"))
            .await
            .unwrap()
            .resolve()
            .await;
        assert_eq!(result, Err(OffloadError::Panicked));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn owned_resolution_accepts_a_result_published_before_polling() {
        let (published, ready) = tokio::sync::oneshot::channel();
        let offloaded = Offloaded::spawn_required(move || {
            published.send(()).unwrap();
            7
        })
        .await
        .unwrap();
        ready.await.unwrap();
        offloaded.ready().await;
        assert_eq!(offloaded.resolve().await, Ok(7));
        assert_eq!(Offloaded::from_ready(9).resolve().await, Ok(9));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn pool_panics_resume_where_the_result_is_taken() {
        let joined = tokio::spawn(async {
            let offloaded = Offloaded::<()>::spawn(|| panic!("tokenizer exploded")).await;
            offloaded.ready().await;
            offloaded.take();
        })
        .await;
        let panic = joined.expect_err("panic propagates").into_panic();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"tokenizer exploded"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_abandoned_await_can_still_take_the_result() {
        let (release, gate) = std::sync::mpsc::channel::<()>();
        let offloaded = Offloaded::spawn(move || {
            gate.recv().unwrap();
            7
        })
        .await;
        release.send(()).unwrap();
        assert_eq!(offloaded.take(), 7);
    }
}
