// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public-API witnesses for the placement retained-memory census
//! (`TracePlacement::memory_census`) over the local and thread-per-core
//! placements. Everything here is driven through the crate's public surface
//! with test backends supplied by the public `TracePlacementFactory` seam; no
//! placement internals are touched.
//!
//! SimClock owns the census budget. Live worker-thread handshakes stay under
//! a defensive watchdog; expiry advances only after the healthy response was
//! consumed and the blocked worker actually entered its census walk.

use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_engine::graph::placement::threads::ThreadPerCoreTracePlacement;
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::execution::{TraceCompletion, TracePlacement};
use aiperf_workloads::graph::placement::{
    GraphPlacementError, LocalTracePlacement, TracePlacementFactory,
};

/// Generous census budget: every healthy worker answers in microseconds, so a
/// multi-second deadline can only be reached by a genuinely stuck worker.
const GENEROUS_BUDGET_NS: i64 = 5_000_000_000;
/// Exact virtual census budget, independent of worker-thread scheduling.
const TIGHT_BUDGET_NS: i64 = 500_000_000;
/// Fail-safe bound on a blocked worker's wait, so a regression that loses the
/// clock-bounded ack fails this test slowly instead of hanging it forever.
const BLOCKING_WORKER_FAILSAFE: Duration = Duration::from_secs(60);

/// Drive a `!Send` census future on a current-thread runtime, matching the
/// reactor discipline the placements themselves use.
fn block_on_local<F: std::future::Future>(future: F) -> F::Output {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime for census witness");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        tokio::time::timeout(Duration::from_secs(5), future)
            .await
            .expect("worker-thread census watchdog")
    })
}

fn marker_name(worker_id: usize) -> String {
    format!("test.census.marker.worker_{worker_id}")
}

/// Builds one marker worker per slot. Each worker records a marker naming its
/// own worker id, so a footprint carrying another worker's marker would prove
/// cross-thread census scope merging.
struct MarkerFactory;

impl TracePlacementFactory for MarkerFactory {
    fn create_backend(
        &self,
        worker_id: usize,
        _clock: Option<Rc<dyn Clock>>,
    ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
        Ok(Rc::new(MarkerWorker { worker_id }))
    }
}

struct MarkerWorker {
    worker_id: usize,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for MarkerWorker {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        Ok(TraceCompletion::Exhausted)
    }
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.unknown(&marker_name(self.worker_id));
    }
    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}

/// Builds a distinctly-labelled backend for the single-reactor placement, so
/// the pool census can be checked for absence of the local placement's label.
struct LocalMarkerFactory;

impl TracePlacementFactory for LocalMarkerFactory {
    fn create_backend(
        &self,
        _worker_id: usize,
        _clock: Option<Rc<dyn Clock>>,
    ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
        Ok(Rc::new(LocalMarkerWorker))
    }
}

struct LocalMarkerWorker;

#[async_trait::async_trait(?Send)]
impl TracePlacement for LocalMarkerWorker {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        Ok(TraceCompletion::Exhausted)
    }
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.unknown("test.census.marker.local_backend");
    }
    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}

fn footprint_untracked(
    entry: &aiperf_workloads::graph::execution::WorkerMemoryCensusEntry,
) -> &Vec<String> {
    &entry
        .result
        .as_ref()
        .unwrap_or_else(|error| {
            panic!("worker {} must answer its census: {error}", entry.worker_id)
        })
        .untracked_owners
}

/// The local placement's default census walks its one inline backend, while
/// the pool fans out to one independent tracker per worker thread. Distinct
/// markers per scope make any cross-scope merge visible, and the pool's
/// worker ids must be unique, stable, and follow the `worker_{index}`
/// convention the protocol-v2 `WorkerStatusEntryV2::worker_id` stream uses.
#[test]
fn local_and_thread_per_core_censuses_report_independent_worker_scopes() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let local = LocalTracePlacement::new(Arc::new(LocalMarkerFactory), clock.clone())
        .expect("local placement over a marker backend");
    let pool = ThreadPerCoreTracePlacement::new(3, Arc::new(MarkerFactory))
        .expect("three-worker pool over marker backends");

    let (local_entries, pool_entries) = block_on_local(async {
        let local_entries = local.memory_census(clock.clone(), GENEROUS_BUDGET_NS).await;
        let pool_entries = pool.memory_census(clock.clone(), GENEROUS_BUDGET_NS).await;
        (local_entries, pool_entries)
    });

    // The single-reactor placement reports exactly one worker-scope entry,
    // carrying only its own backend's label.
    assert_eq!(local_entries.len(), 1, "local placement has one worker");
    assert_eq!(local_entries[0].worker_id, "worker_0");
    let local_untracked = footprint_untracked(&local_entries[0]);
    assert!(
        local_untracked.contains(&"test.census.marker.local_backend".to_owned()),
        "local census must walk the inline backend: {local_untracked:?}"
    );
    assert!(
        !local_untracked.contains(&marker_name(0)),
        "local census must not see pool worker state: {local_untracked:?}"
    );

    // The pool reports one entry per worker, in worker-index order, with
    // unique identities.
    assert_eq!(pool_entries.len(), 3, "one census entry per pool worker");
    let worker_ids: BTreeSet<&str> = pool_entries
        .iter()
        .map(|entry| entry.worker_id.as_str())
        .collect();
    assert_eq!(
        worker_ids.len(),
        pool_entries.len(),
        "pool census worker ids must be unique"
    );
    for (index, entry) in pool_entries.iter().enumerate() {
        assert_eq!(entry.worker_id, format!("worker_{index}"));
        let untracked = footprint_untracked(entry);
        assert!(
            untracked.contains(&marker_name(index)),
            "worker {index} census must carry its own marker: {untracked:?}"
        );
        for other in 0..pool_entries.len() {
            if other != index {
                assert!(
                    !untracked.contains(&marker_name(other)),
                    "worker {index} census must not merge worker {other}'s scope: {untracked:?}"
                );
            }
        }
        assert!(
            !untracked.contains(&"test.census.marker.local_backend".to_owned()),
            "pool census must not merge the local placement's scope: {untracked:?}"
        );
    }

    drop(local);
    drop(pool);
}

/// Factory whose worker 1 blocks inside its census walk until the test
/// releases it (or the fail-safe elapses), while worker 0 answers promptly.
struct BlockingFactory {
    entered: mpsc::Sender<usize>,
    release: Arc<Mutex<mpsc::Receiver<()>>>,
}

impl TracePlacementFactory for BlockingFactory {
    fn create_backend(
        &self,
        worker_id: usize,
        _clock: Option<Rc<dyn Clock>>,
    ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
        if worker_id == 0 {
            return Ok(Rc::new(MarkerWorker { worker_id }));
        }
        Ok(Rc::new(BlockingWorker {
            worker_id,
            entered: self.entered.clone(),
            release: self.release.clone(),
        }))
    }
}

struct BlockingWorker {
    worker_id: usize,
    entered: mpsc::Sender<usize>,
    release: Arc<Mutex<mpsc::Receiver<()>>>,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for BlockingWorker {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        Ok(TraceCompletion::Exhausted)
    }
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        let _ = self.entered.send(self.worker_id);
        // Block past the census budget; the fail-safe keeps a broken
        // clock-bounded ack from hanging the placement's Drop (which joins
        // this worker thread).
        let _ = self
            .release
            .lock()
            .expect("release mutex is never poisoned")
            .recv_timeout(BLOCKING_WORKER_FAILSAFE);
        tracker.unknown(&marker_name(self.worker_id));
    }
    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}

/// A worker that cannot answer within the clock budget must be reported as a
/// bounded per-worker error — never silently dropped, and never allowed to
/// fail or hang the census. The healthy worker's answer is unaffected.
#[test]
fn expired_ack_budget_reports_the_blocked_worker_without_failing_the_census() {
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let pool = ThreadPerCoreTracePlacement::new(
        2,
        Arc::new(BlockingFactory {
            entered: entered_tx,
            release: Arc::new(Mutex::new(release_rx)),
        }),
    )
    .expect("two-worker pool with one blocking census worker");
    // Declared after the pool so unwinding releases the blocked worker before
    // the pool's Drop joins it, even if a handshake assertion fails.
    struct ReleaseOnDrop(Option<mpsc::Sender<()>>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            if let Some(release) = self.0.take() {
                let _ = release.send(());
            }
        }
    }
    let mut release = ReleaseOnDrop(Some(release_tx));
    let sim = Rc::new(SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    let entries = block_on_local(async {
        let census = pool.memory_census(clock, TIGHT_BUDGET_NS);
        tokio::pin!(census);
        let mut blocked_entered = false;
        tokio::select! {
            _ = &mut census => panic!("census finished while the blocked worker was held"),
            () = async {
                // timeout_at arms one timer per acknowledgement in worker order.
                // The second timer proves worker 0's answer has been consumed;
                // advancing sooner would race the healthy OS thread's reply.
                while sim.scheduled_count() < 2 || !blocked_entered {
                    blocked_entered |= entered_rx.try_recv().is_ok_and(|id| id == 1);
                    tokio::task::yield_now().await;
                }
            } => {},
        }
        sim.advance_to(TIGHT_BUDGET_NS - 1);
        assert!(
            futures::poll!(&mut census).is_pending(),
            "budget cannot expire early"
        );
        sim.advance_to(TIGHT_BUDGET_NS);
        let entries = census.await;
        assert_eq!(sim.now_ns(), TIGHT_BUDGET_NS);
        entries
    });
    release
        .0
        .take()
        .unwrap()
        .send(())
        .expect("blocking worker outlives census");

    assert_eq!(entries.len(), 2, "every worker is reported, none dropped");
    assert_eq!(entries[0].worker_id, "worker_0");
    assert!(
        footprint_untracked(&entries[0]).contains(&marker_name(0)),
        "the healthy worker answers regardless of its blocked peer"
    );
    assert_eq!(entries[1].worker_id, "worker_1");
    let error = entries[1]
        .result
        .as_ref()
        .expect_err("the blocked worker cannot answer within budget")
        .clone();
    assert!(
        error.contains("worker 1") && error.contains("exceeded its memory census budget"),
        "the blocked worker must be reported as budget-exceeded: {error}"
    );

    drop(pool);
}

/// Factory whose worker 1 panics inside its census walk, killing that worker
/// thread, while worker 0 keeps answering.
struct PanicOnCensusFactory;

impl TracePlacementFactory for PanicOnCensusFactory {
    fn create_backend(
        &self,
        worker_id: usize,
        _clock: Option<Rc<dyn Clock>>,
    ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
        if worker_id == 0 {
            return Ok(Rc::new(MarkerWorker { worker_id }));
        }
        Ok(Rc::new(PanickingWorker { worker_id }))
    }
}

struct PanickingWorker {
    worker_id: usize,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for PanickingWorker {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        Ok(TraceCompletion::Exhausted)
    }
    fn record_memory(&self, _tracker: &mut MemoryTracker) {
        panic!(
            "intentional census panic under test from worker {}",
            self.worker_id
        );
    }
    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}

/// A worker whose thread dies mid-census answers that census with an
/// exited-worker error, and every later census reports the worker unavailable
/// because its control channel is gone. Both outcomes are bounded per-worker
/// errors; the surviving worker keeps answering, and the run never fails.
#[test]
fn exited_then_unavailable_worker_is_reported_without_failing_the_census() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::exited_then_unavailable_worker_is_reported_without_failing_the_census"
        ),
        &[],
    ) {
        return;
    }
    let pool = ThreadPerCoreTracePlacement::new(2, Arc::new(PanicOnCensusFactory))
        .expect("two-worker pool with one panicking census worker");
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());

    let first = block_on_local(async {
        // Silence the panic hook for the intentional worker-thread panic so
        // the test's own output stays readable.
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let entries = pool.memory_census(clock.clone(), GENEROUS_BUDGET_NS).await;
        std::panic::set_hook(previous_hook);
        entries
    });

    assert_eq!(first.len(), 2, "every worker is reported, none dropped");
    assert_eq!(first[0].worker_id, "worker_0");
    assert!(
        footprint_untracked(&first[0]).contains(&marker_name(0)),
        "the surviving worker answers its census"
    );
    assert_eq!(first[1].worker_id, "worker_1");
    let error = first[1]
        .result
        .as_ref()
        .expect_err("a worker that panics mid-census cannot answer")
        .clone();
    assert!(
        error.contains("worker 1") && error.contains("exited before answering its memory census"),
        "the first census must report the worker's exit: {error}"
    );

    // Once the dead worker's unwind has dropped its control receiver, sends
    // fail and the census reports the worker unavailable. Poll with a bounded
    // budget because the send-failure arm opens only after the thread's
    // unwind completes.
    let error = block_on_local(async {
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                let entries = pool.memory_census(clock.clone(), GENEROUS_BUDGET_NS).await;
                assert_eq!(entries.len(), 2, "the dead worker is still reported");
                assert!(
                    entries[0].result.is_ok(),
                    "the surviving worker keeps answering"
                );
                let error = entries[1]
                    .result
                    .as_ref()
                    .expect_err("the dead worker never answers again")
                    .clone();
                if error.contains("is unavailable for memory census") {
                    break error;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("dead worker becomes unavailable within the original one-second watchdog")
    });
    assert!(
        error.contains("worker 1"),
        "the unavailable report must name the worker: {error}"
    );

    drop(pool);
}
