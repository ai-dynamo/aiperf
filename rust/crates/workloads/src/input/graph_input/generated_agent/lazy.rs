// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lazy tree planning for duration-bounded `generated_agent` streams.
//!
//! A finite plan is planned whole, up front, under the eager run-wide bounds.
//! A duration-bounded stream with no `num_sessions` has no finite tree set to
//! plan that way, so tree `i` is planned only when the arrival layer first asks
//! for it, and the run never holds more than a bounded window of planned trees.
//!
//! Planning (seeded sampling, no tokenizer) is pure, `Send` and CPU-bound, so
//! it runs on the blocking pool for live clocks and in the consumer's poll for
//! virtual clocks, through the same bounded channel. The consumer — the
//! graph executor's local thread — pulls planned trees one at a time and lowers
//! them there, because lowering is a `&self` method on a deliberately `!Send`
//! source whose per-tree state cannot cross to the blocking pool: the
//! trace-instance sequence is an `Rc<Cell<u64>>` minted inside the lowering
//! path, beside the `Rc<dyn Clock>` and the `RefCell` content and stream state
//! the path borrows.
//!
//! The window is bounded twice, matching the oracle's `LOAD_AHEAD`:
//!
//! - **By count.** At most [`MAX_UNSTARTED_TREES`] planned-but-unstarted trees
//!   are held, so a high arrival rate cannot grow the backlog without bound.
//! - **By stored tokens.** The window holds at most [`STORED_TOKEN_BUDGET`]
//!   stored prompt tokens, so a few enormous trees cannot either.
//!
//! The time half of the oracle's bound (load two seconds ahead) is applied by
//! the source that consumes the pump, against the injected clock: the pump
//! bounds its backlog by count and by stored tokens, and the source *lowers* —
//! synthesizes and interns — a tree only once its slot starts within
//! [`LOAD_AHEAD_NS`]. Planning is pure seeded sampling that holds no content, so
//! the memory the bound exists to cap is the lowered segment layers, and those
//! are time-bounded.

use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicI64, AtomicIsize, Ordering};

use crate::graph::generated_agent::plan::{TreePlan, TreeTruncation};
use crate::graph::generated_agent::{PlannedTree, TreePlanner};
use crate::graph::workload::GraphWorkloadError;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

/// The oracle's `LOAD_AHEAD`: a tree is lowered at most this far before it
/// starts. The oracle's scheduler admits a chunk once
/// `start <= now + LOAD_AHEAD`.
///
/// The time half of the window is applied by the source that consumes the pump,
/// against the injected clock — not by the pump, which only knows tree order,
/// not arrival time.
pub const LOAD_AHEAD_NS: i64 = 2_000_000_000;

/// At most this many planned-but-unstarted trees are held at once.
pub const MAX_UNSTARTED_TREES: usize = 256;

/// The stored-token budget the planned-but-unstarted window holds.
///
/// A memory bound, for the same reason the eager run-wide bound on a finite plan
/// (`Limits::eager_stored_tokens`) is one: a buffered tree holds every node's
/// full cumulative prompt. The two are independent — this bounds the live
/// look-ahead window, that one bounds a whole eager plan, and a host can move
/// either without moving the other.
pub const STORED_TOKEN_BUDGET: u64 = 256 * 1024 * 1024;

/// The two count/token bounds of the lazy lookahead window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookaheadBounds {
    /// Most planned-but-unstarted trees the window holds.
    pub max_unstarted_trees: usize,
    /// Most stored prompt tokens the window holds.
    pub stored_token_budget: u64,
}

impl LookaheadBounds {
    /// The default bounds: 256 unstarted trees and 256 Mi stored tokens.
    #[must_use]
    pub const fn spec_default() -> Self {
        Self {
            max_unstarted_trees: MAX_UNSTARTED_TREES,
            stored_token_budget: STORED_TOKEN_BUDGET,
        }
    }
}

impl Default for LookaheadBounds {
    fn default() -> Self {
        Self::spec_default()
    }
}

/// A pure, `Send` plan of one tree, produced off the executor's thread.
///
/// Implemented by [`TreePlanner`] in production; tests substitute a fake so the
/// window bounds can be exercised without a profile.
///
/// The index space is unbounded: the lazy source is installed only for a
/// duration-bounded stream, where the planner reports no finite tree count
/// (`generated_agent.rs` refuses the lazy path for a finite plan). The stream
/// ends because its slots retire past the duration deadline, not because the
/// pump runs out of indices.
pub trait TreePlanSource: Send + Sync + 'static {
    /// Plan tree `index`. Pure: seeded sampling, no tokenizer.
    fn plan(&self, index: usize) -> Result<TreePlan, GraphWorkloadError>;
}

impl TreePlanSource for TreePlanner {
    fn plan(&self, index: usize) -> Result<TreePlan, GraphWorkloadError> {
        self.plan_tree_with_report(index).map_err(|error| {
            GraphWorkloadError(format!("planning generated_agent tree {index}: {error}"))
        })
    }
}

/// One planned tree handed to the consumer, holding its share of the window.
///
/// The stored-token permit is released when this value drops — that is, when
/// the consumer has lowered and emitted the tree and no longer holds it as
/// planned-but-unstarted.
pub struct PlannedUnit {
    /// The planned tree.
    pub tree: PlannedTree,
    /// The tree's stored unique prompt tokens.
    pub stored_prompt_tokens: u64,
    /// Why a per-tree limit cut the tree short, if one did; such a tree is
    /// reported, not refused.
    pub truncated: Option<TreeTruncation>,
    /// The tree's reservation in the window's stored-token budget. Held only
    /// for its `Drop`: releasing it is what lets the pump plan the next tree
    /// once this one is no longer planned-but-unstarted.
    _permit: OwnedSemaphorePermit,
}

impl std::fmt::Debug for PlannedUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlannedUnit")
            .field("index", &self.tree.index)
            .field("stored_prompt_tokens", &self.stored_prompt_tokens)
            .finish_non_exhaustive()
    }
}

/// Decrement the window's tree count.
///
/// The producer counts a tree only once its send succeeded, so a receive can
/// beat the matching increment. The counter is signed for exactly that reason:
/// the consumer's decrement takes it transiently negative and the producer's
/// increment then cancels it, so the count converges on the channel's true
/// occupancy. A saturating decrement would instead discard that decrement and
/// leave the later increment standing, drifting the count upward by one per
/// race — and the count is what the window's bound is measured through, so the
/// drift would read as a bound violation that never happened. The accessors
/// clamp at zero, which is what a reader sees inside that window.
#[cfg(test)]
fn decrement_trees(counter: &AtomicIsize, amount: isize) {
    counter.fetch_sub(amount, Ordering::Relaxed);
}

/// Decrement the window's stored-token count.
///
/// See [`decrement_trees`] for why the counter is signed.
#[cfg(test)]
fn decrement_tokens(counter: &AtomicI64, amount: i64) {
    counter.fetch_sub(amount, Ordering::Relaxed);
}

#[cfg(test)]
std::thread_local! {
    static BLOCKING_PLAN_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Reset and return the calling reactor's blocking-plan dispatch count.
#[cfg(test)]
pub(super) fn take_blocking_plan_calls() -> u64 {
    BLOCKING_PLAN_CALLS.with(|count| count.replace(0))
}

/// Where the pump runs each plan.
///
/// Production plans on the blocking pool: a planner is CPU-bound and would
/// otherwise stall the runtime's async workers. A consumer that yields to the
/// pump cannot make that plan run, though — the blocking pool schedules on its
/// own threads, so a consumer's poll budget is a guess about thread
/// availability rather than a bound on the work, and under load the guess
/// fails. Tests that assert on the pump's progress within a fixed number of
/// polls therefore ask for `PlanDispatch::Inline`, which makes that progress
/// a function of the polls alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanDispatch {
    /// Run each plan on the blocking pool.
    Blocking,
    /// Run each plan inline, on the consumer's own poll.
    ///
    /// Required on a virtual clock: a passive host cannot observe or drive
    /// blocking-pool readiness. Live clocks retain [`Self::Blocking`].
    Inline,
}

/// The window's occupancy counters, shared between the pump and its producer
/// task.
///
/// The window's bound is enforced by the channel's capacity and the stored-token
/// semaphore; these counters only make that bound observable, and only the
/// window-bound tests read them, so the production build maintains nothing.
#[cfg(test)]
type WindowCounters = (Arc<AtomicIsize>, Arc<AtomicI64>);

/// The production shape of the window's occupancy counters: nothing to maintain.
#[cfg(not(test))]
struct WindowCounters;

type InlineProducer = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>;

enum PlanningTask {
    Blocking(JoinHandle<()>),
    Inline(Option<InlineProducer>),
}

/// Plans the trees requested by the consumer under a bounded window.
///
/// The pump owns one producer future, polled by a background task for live
/// clocks or directly by its consumer for virtual clocks. The same body plans
/// one requested tree, reserves its stored-token share, and sends it into a channel
/// of capacity [`LookaheadBounds::max_unstarted_trees`]. The consumer pulls one
/// tree at a time; the channel's capacity and the token semaphore are what
/// bound the window.
///
/// Planning is pure per index ([`TreePlanSource::plan`] seeds its own stream
/// from the index), so the pump never has to walk the indices in order: a
/// request names one index and the pump plans exactly that one. A pump that
/// instead planned `start_index..` would produce every slot's next tree before
/// any of them was due, which both pins the budget on trees nobody is waiting
/// for and lets the consumer accumulate a gated slot's whole sequential future.
pub struct LazyTreePlanPump {
    requests: mpsc::Sender<u64>,
    rx: mpsc::Receiver<Result<PlannedUnit, GraphWorkloadError>>,
    /// Planned-but-unstarted trees in the window, and their stored prompt
    /// tokens.
    ///
    /// Test-only: the window's bound is enforced by the channel and the
    /// semaphore, and these counters exist so a test can measure the bound the
    /// channel enforces. Production pays nothing for them.
    #[cfg(test)]
    buffered: Arc<AtomicIsize>,
    #[cfg(test)]
    buffered_tokens: Arc<AtomicI64>,
    cancel: CancellationToken,
    task: PlanningTask,
}

#[cfg(test)]
impl std::fmt::Debug for LazyTreePlanPump {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyTreePlanPump")
            .field("buffered", &self.buffered.load(Ordering::Relaxed).max(0))
            .finish_non_exhaustive()
    }
}

impl LazyTreePlanPump {
    /// Construct an inline pump whose progress belongs to the consumer poll.
    ///
    /// Test-only convenience constructor. Production selects the same dispatch
    /// from its injected clock, never from an environment variable or flag.
    #[cfg(test)]
    pub fn spawn_inline(source: Arc<dyn TreePlanSource>, bounds: LookaheadBounds) -> Self {
        Self::spawn_with(source, bounds, PlanDispatch::Inline)
    }

    /// Spawn a pump planning the trees `source` is asked for, where `dispatch`
    /// says.
    ///
    /// Blocking dispatch retains a Tokio task and requires a running runtime.
    /// Inline dispatch retains the same producer future and drives it only from
    /// [`Self::poll_plan`], with no dependency on a global task queue.
    pub(super) fn spawn_with(
        source: Arc<dyn TreePlanSource>,
        bounds: LookaheadBounds,
        dispatch: PlanDispatch,
    ) -> Self {
        let capacity = bounds.max_unstarted_trees.max(1);
        let (tx, rx) = mpsc::channel(capacity);
        // The consumer asks for at most one plan per live stream slot, so the
        // request backlog is bounded by the slot count. Sizing it by the
        // response channel's capacity is not a bound on that backlog: once the
        // stream count saturates the window budget this is one, and the consumer
        // then sends a single request per turn and re-asks after each answer.
        // That costs round trips, not correctness — it breaks out of the request
        // loop on a full backlog and asks again on the next turn.
        let (requests, request_rx) = mpsc::channel(capacity);
        let permits = Arc::new(Semaphore::new(
            usize::try_from(bounds.stored_token_budget)
                .unwrap_or(usize::MAX)
                .min(Semaphore::MAX_PERMITS),
        ));
        #[cfg(test)]
        let buffered = Arc::new(AtomicIsize::new(0));
        #[cfg(test)]
        let buffered_tokens = Arc::new(AtomicI64::new(0));
        #[cfg(test)]
        let counters: WindowCounters = (Arc::clone(&buffered), Arc::clone(&buffered_tokens));
        #[cfg(not(test))]
        let counters = WindowCounters;
        let cancel = CancellationToken::new();
        // One producer body, with only its polling owner selected here.
        // Blocking retains its original global Tokio task. Inline is polled
        // by the consumer, so a passive reactor needs no ambient task queue.
        let producer = run(
            source,
            request_rx,
            tx,
            permits,
            cancel.clone(),
            counters,
            bounds.stored_token_budget,
            dispatch,
        );
        let task = match dispatch {
            PlanDispatch::Blocking => PlanningTask::Blocking(tokio::spawn(producer)),
            PlanDispatch::Inline => PlanningTask::Inline(Some(Box::pin(producer))),
        };
        Self {
            requests,
            rx,
            #[cfg(test)]
            buffered,
            #[cfg(test)]
            buffered_tokens,
            cancel,
            task,
        }
    }

    /// Ask the pump to plan `index`.
    ///
    /// Returns whether the request was queued. A `false` means the pump has
    /// stopped or its request backlog is full; the caller treats both the same
    /// way and simply asks again on a later turn, so this reports the outcome
    /// rather than a unit error that carries neither cause.
    pub fn request(&self, index: u64) -> bool {
        self.requests.try_send(index).is_ok()
    }

    /// Pull the next planned tree, or `None` once the pump has stopped.
    ///
    /// `None` means the pump task ended — it was cancelled, dropped, or stopped
    /// after a failure — not that the index space ran out: the lazy source only
    /// ever runs against a duration-bounded stream, so its indices never end.
    ///
    /// A planning or bound failure is returned once; the pump then stops.
    ///
    /// Production drives the pump through [`Self::poll_plan`], which the source
    /// can poll without holding a borrow across an await. This convenience
    /// wrapper is what the window-bound tests await.
    #[cfg(test)]
    pub async fn next(&mut self) -> Option<Result<PlannedUnit, GraphWorkloadError>> {
        std::future::poll_fn(|cx| self.poll_plan(cx)).await
    }

    fn poll_producer(&mut self, cx: &mut std::task::Context<'_>) {
        if let PlanningTask::Inline(producer) = &mut self.task
            && (self.cancel.is_cancelled()
                || producer
                    .as_mut()
                    .is_some_and(|future| future.as_mut().poll(cx).is_ready()))
        {
            *producer = None;
        }
    }

    /// Poll the next planned tree.
    ///
    /// A consumer that owns the pump behind interior mutability drives this
    /// through [`std::future::poll_fn`], so the receiver is never borrowed
    /// across a suspension point and a dropped wait loses nothing but the poll.
    pub fn poll_plan(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<PlannedUnit, GraphWorkloadError>>> {
        self.poll_producer(cx);
        let poll = self.rx.poll_recv(cx);
        #[cfg(test)]
        {
            // Only a planned tree was ever counted into the window: the producer
            // returns before its increments on every error path, so an error
            // item must not decrement. Decrementing it would drive the counter
            // negative and `buffered()` would then report a window smaller than
            // the one the channel actually holds.
            if let std::task::Poll::Ready(Some(Ok(unit))) = &poll {
                decrement_trees(&self.buffered, 1);
                decrement_tokens(
                    &self.buffered_tokens,
                    i64::try_from(unit.stored_prompt_tokens).unwrap_or(i64::MAX),
                );
            }
        }
        poll
    }

    /// Planned-but-unstarted trees currently held in the window.
    ///
    /// The window's bound is observable only through this accessor, so it
    /// exists for the tests that measure it.
    #[cfg(test)]
    #[must_use]
    pub fn buffered(&self) -> usize {
        self.buffered.load(Ordering::Relaxed).max(0).unsigned_abs()
    }

    /// Stored prompt tokens currently held in the window.
    #[cfg(test)]
    #[must_use]
    pub fn buffered_tokens(&self) -> u64 {
        self.buffered_tokens
            .load(Ordering::Relaxed)
            .max(0)
            .unsigned_abs()
    }

    /// Stop planning and drop the window.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }
}

impl Drop for LazyTreePlanPump {
    fn drop(&mut self) {
        self.cancel();
        if let PlanningTask::Blocking(join) = &self.task {
            join.abort();
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run(
    source: Arc<dyn TreePlanSource>,
    requests: mpsc::Receiver<u64>,
    tx: mpsc::Sender<Result<PlannedUnit, GraphWorkloadError>>,
    permits: Arc<Semaphore>,
    cancel: CancellationToken,
    counters: WindowCounters,
    stored_token_budget: u64,
    dispatch: PlanDispatch,
) {
    let mut requests = requests;
    #[cfg(test)]
    let (buffered, buffered_tokens) = counters;
    // The production bundle is empty — the window's bound is enforced by the
    // channel and the semaphore — so the pattern consumes it and binds nothing.
    #[cfg(not(test))]
    let WindowCounters = counters;
    // The consumer names the indices it wants, so the pump plans exactly those
    // and holds nothing else. It never walks the index space on its own: doing
    // so would plan every slot's next tree before any of them was due, pinning
    // the window's budget on trees nobody is waiting for.
    while let Some(index) = requests.recv().await {
        if cancel.is_cancelled() {
            return;
        }
        // The window's index space is `u64`; the planner's is `usize`. An index
        // that cannot be represented is refused rather than truncated, because
        // truncation would plan a different tree than the one asked for.
        let Ok(plan_index) = usize::try_from(index) else {
            let _ = tx
                .send(Err(GraphWorkloadError(format!(
                    "generated_agent lazy planning: tree index {index} is not representable \
                     on this platform"
                ))))
                .await;
            return;
        };
        let planned = match dispatch {
            PlanDispatch::Blocking => {
                #[cfg(test)]
                BLOCKING_PLAN_CALLS.with(|count| count.set(count.get() + 1));
                let planner = Arc::clone(&source);
                tokio::task::spawn_blocking(move || planner.plan(plan_index)).await
            }
            PlanDispatch::Inline => Ok(source.plan(plan_index)),
        };
        let plan = match planned {
            Ok(Ok(plan)) => plan,
            Ok(Err(error)) => {
                let _ = tx.send(Err(error)).await;
                return;
            }
            Err(join_error) => {
                let _ = tx
                    .send(Err(GraphWorkloadError(format!(
                        "generated_agent lazy planning task failed: {join_error}"
                    ))))
                    .await;
                return;
            }
        };
        let tokens = plan.stored_prompt_tokens;
        if tokens > stored_token_budget {
            let _ = tx
                .send(Err(GraphWorkloadError(format!(
                    "generated_agent lazy lookahead: tree {index} stores {tokens} prompt tokens, \
                     over the {stored_token_budget}-token lookahead budget"
                ))))
                .await;
            return;
        }
        // `Semaphore` counts in `u32`; a window budget above that is refused
        // rather than silently truncated.
        let Ok(permits_wanted) = u32::try_from(tokens) else {
            let _ = tx
                .send(Err(GraphWorkloadError(format!(
                    "generated_agent lazy lookahead: tree {index} stores {tokens} prompt tokens, \
                     which exceeds the representable window budget"
                ))))
                .await;
            return;
        };
        let Ok(permit) = Arc::clone(&permits)
            .acquire_many_owned(permits_wanted)
            .await
        else {
            return;
        };
        let unit = PlannedUnit {
            tree: plan.tree,
            stored_prompt_tokens: tokens,
            truncated: plan.truncated,
            _permit: permit,
        };
        if tx.send(Ok(unit)).await.is_err() {
            return;
        }
        #[cfg(test)]
        {
            // Count the tree only once it is actually in the window. Counting
            // before the send would let the producer's blocked send hold one
            // tree beyond the channel's capacity, so the reported window could
            // exceed the bound the channel enforces.
            buffered.fetch_add(1, Ordering::Relaxed);
            buffered_tokens.fetch_add(i64::try_from(tokens).unwrap_or(i64::MAX), Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::thread::ThreadId;

    use crate::graph::generated_agent::PlannedTree;
    use crate::graph::generated_agent::plan::TreePlan;

    use super::*;

    /// A fake planner: fixed per-tree stored tokens and the thread each plan ran
    /// on.
    struct FakeSource {
        tokens: u64,
        /// The truncation every odd-indexed plan reports.
        odd_truncation: Option<TreeTruncation>,
        threads: Mutex<Vec<ThreadId>>,
    }

    impl FakeSource {
        fn new(tokens: u64) -> Arc<Self> {
            Arc::new(Self {
                tokens,
                odd_truncation: None,
                threads: Mutex::new(Vec::new()),
            })
        }

        /// A planner whose odd-indexed trees are cut short for `reason`.
        fn truncating_odd(tokens: u64, reason: TreeTruncation) -> Arc<Self> {
            Arc::new(Self {
                tokens,
                odd_truncation: Some(reason),
                threads: Mutex::new(Vec::new()),
            })
        }

        /// How many trees the pump has actually planned.
        fn planned(&self) -> usize {
            self.threads.lock().unwrap().len()
        }
    }

    impl TreePlanSource for FakeSource {
        fn plan(&self, index: usize) -> Result<TreePlan, GraphWorkloadError> {
            self.threads
                .lock()
                .unwrap()
                .push(std::thread::current().id());
            Ok(TreePlan {
                tree: PlannedTree {
                    index,
                    top_level_arrival_ms: None,
                    restart_delay_ms: 0,
                    root_final: 0,
                    total_input_tokens: self.tokens,
                    sessions: Vec::new(),
                    nodes: Vec::new(),
                    compaction_operations: Vec::new(),
                },
                truncated: self.odd_truncation.filter(|_| index % 2 == 1),
                stored_prompt_tokens: self.tokens,
            })
        }
    }

    /// Poll the bounded inline producer without consuming any buffered plan.
    fn let_the_pump_run_ahead(pump: &mut LazyTreePlanPump) {
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        pump.poll_producer(&mut cx);
    }

    #[test]
    fn inline_pump_progress_is_owned_by_the_consumer_poll() {
        use std::future::Future;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let _entered = runtime.enter();
        // Merely enter the runtime; never drive its global task queue.
        let source = FakeSource::new(10);
        let mut pump =
            LazyTreePlanPump::spawn_inline(source.clone(), LookaheadBounds::spec_default());
        assert!(pump.request(0));
        let mut next = Box::pin(pump.next());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(
            matches!(
                next.as_mut().poll(&mut cx),
                std::task::Poll::Ready(Some(Ok(_)))
            ),
            "inline planning must progress without any global Tokio task being driven"
        );
        assert_eq!(source.planned(), 1);
    }

    /// Planning runs on the blocking pool, never on the consumer's thread.
    #[tokio::test]
    async fn planning_runs_off_the_consumer_thread() {
        let source = FakeSource::new(10);
        let consumer = std::thread::current().id();
        let mut pump = LazyTreePlanPump::spawn_with(
            source.clone(),
            LookaheadBounds::spec_default(),
            PlanDispatch::Blocking,
        );
        for index in 0..3u64 {
            assert!(pump.request(index), "the request is queued");
        }
        let mut planned = Vec::new();
        for _ in 0..3 {
            planned.push(pump.next().await.unwrap().unwrap().tree.index);
        }
        assert_eq!(planned, vec![0, 1, 2]);
        let threads = source.threads.lock().unwrap().clone();
        assert_eq!(threads.len(), 3);
        assert!(
            threads.iter().all(|thread| *thread != consumer),
            "every plan ran on the blocking pool, not the consumer thread"
        );
    }

    /// A planned unit carries the planner's truncation reason, and only for the
    /// trees the planner actually cut short.
    #[tokio::test]
    async fn a_planned_unit_carries_its_truncation_reason() {
        let source = FakeSource::truncating_odd(10, TreeTruncation::NodeLimit);
        let mut pump = LazyTreePlanPump::spawn_inline(source, LookaheadBounds::spec_default());
        for index in 0..2u64 {
            assert!(pump.request(index), "the request is queued");
        }
        let first = pump.next().await.unwrap().unwrap();
        let second = pump.next().await.unwrap().unwrap();
        assert_eq!((first.tree.index, first.truncated), (0, None));
        assert_eq!(
            (second.tree.index, second.truncated),
            (1, Some(TreeTruncation::NodeLimit))
        );
    }

    /// The pump plans exactly the trees it is asked for and no others.
    ///
    /// This is the property the whole window rests on. A pump that walked the
    /// index space on its own would plan every slot's next tree before any of
    /// them was due, pinning the window's budget on trees nobody is waiting for
    /// and letting a consumer accumulate a gated slot's entire future.
    #[tokio::test]
    async fn the_pump_plans_only_what_is_asked_for() {
        let source = FakeSource::new(10);
        let mut pump =
            LazyTreePlanPump::spawn_inline(source.clone(), LookaheadBounds::spec_default());
        assert!(pump.request(7), "the request is queued");
        let_the_pump_run_ahead(&mut pump);
        assert_eq!(
            source.planned(),
            1,
            "the pump planned trees nobody asked for"
        );
        assert_eq!(pump.buffered(), 1);
        assert_eq!(pump.next().await.unwrap().unwrap().tree.index, 7);
    }

    /// The window never holds more than `max_unstarted_trees` planned trees,
    /// however fast the planner can produce them.
    #[tokio::test]
    async fn the_unstarted_window_is_bounded_by_count() {
        let source = FakeSource::new(10);
        let bounds = LookaheadBounds {
            max_unstarted_trees: 4,
            stored_token_budget: STORED_TOKEN_BUDGET,
        };
        let mut pump = LazyTreePlanPump::spawn_inline(source, bounds);
        for index in 0..32u64 {
            // The backlog fills once the channel is full; the caller retries.
            let _ = pump.request(index);
        }
        let_the_pump_run_ahead(&mut pump);
        assert!(
            pump.buffered() >= 1 && pump.buffered() <= bounds.max_unstarted_trees,
            "the window held {} trees, over the {} bound",
            pump.buffered(),
            bounds.max_unstarted_trees
        );
        // The consumer still receives trees in order.
        let first = pump.next().await.unwrap().unwrap();
        assert_eq!(first.tree.index, 0);
    }

    /// The window never holds more than the stored-token budget, however large
    /// individual trees are.
    #[tokio::test]
    async fn the_unstarted_window_is_bounded_by_stored_tokens() {
        let source = FakeSource::new(100);
        let bounds = LookaheadBounds {
            max_unstarted_trees: MAX_UNSTARTED_TREES,
            stored_token_budget: 350,
        };
        let mut pump = LazyTreePlanPump::spawn_inline(source, bounds);
        for index in 0..32u64 {
            let _ = pump.request(index);
        }
        let_the_pump_run_ahead(&mut pump);
        // Three 100-token trees fit the 350-token budget; a fourth would not.
        assert!(
            pump.buffered() >= 1 && pump.buffered() <= 3,
            "the token bound held {} trees, not the 3 the budget allows",
            pump.buffered()
        );
        assert!(
            pump.buffered_tokens() <= bounds.stored_token_budget,
            "the window held {} stored tokens, over the {} budget",
            pump.buffered_tokens(),
            bounds.stored_token_budget
        );
        let first = pump.next().await.unwrap().unwrap();
        assert_eq!(first.stored_prompt_tokens, 100);
    }

    /// A tree larger than the whole window is refused, naming the tree and the
    /// budget, rather than stalling the pump forever.
    #[tokio::test]
    async fn a_tree_over_the_window_budget_is_refused() {
        let source = FakeSource::new(500);
        let bounds = LookaheadBounds {
            max_unstarted_trees: MAX_UNSTARTED_TREES,
            stored_token_budget: 100,
        };
        let mut pump = LazyTreePlanPump::spawn_with(source, bounds, PlanDispatch::Blocking);
        assert!(pump.request(0), "the request is queued");
        let error = pump.next().await.unwrap().unwrap_err();
        assert!(error.0.contains("tree 0"), "{}", error.0);
        assert!(error.0.contains("100"), "{}", error.0);
        assert!(
            pump.next().await.is_none(),
            "the pump stops after a refusal"
        );
    }

    /// A planner error is surfaced once and stops the pump.
    #[tokio::test]
    async fn a_planning_error_is_surfaced_once() {
        struct Failing;
        impl TreePlanSource for Failing {
            fn plan(&self, index: usize) -> Result<TreePlan, GraphWorkloadError> {
                Err(GraphWorkloadError(format!("boom at tree {index}")))
            }
        }
        let mut pump = LazyTreePlanPump::spawn_with(
            Arc::new(Failing),
            LookaheadBounds::spec_default(),
            PlanDispatch::Blocking,
        );
        assert!(pump.request(0), "the request is queued");
        let error = pump.next().await.unwrap().unwrap_err();
        assert_eq!(error.0, "boom at tree 0");
        assert!(pump.next().await.is_none());
    }
}
