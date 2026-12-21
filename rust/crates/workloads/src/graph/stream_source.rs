// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed-loop stream pacing for source-paced graph roots.
//!
//! A source-paced profile describes its load as `C` concurrent streams. Root
//! `i` runs on slot `i mod C`. A slot's first root starts `slot × startup`
//! after the source starts; every later root starts its own restart delay
//! after its slot predecessor's *anchor* node finishes, which is not the same
//! instant as the predecessor's trace completing. No root starts at or after
//! the start deadline.
//!
//! The anchor is observed through [`StreamAnchorBoard`], a `Send + Sync`
//! handle the execution-event sink feeds from whichever thread a node settles
//! on. Only the anchor node of each in-flight root is recorded, so the board
//! holds at most one entry per in-flight root. A root whose anchor is never
//! reported (for example an anchor that failed before it produced a report)
//! releases its slot when the trace completes instead.
//!
//! Waiting runs on the injected [`Clock`]; nothing here reads wall time.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};

use aiperf_core::clock::Clock;
use aiperf_core::model::graph::model::GraphTraceProgram;
use async_trait::async_trait;
use tokio::sync::Notify;

use crate::graph::workload::{GraphTraceInstanceSequence, GraphTraceSource, GraphWorkloadError};

const NS_PER_MS: i64 = 1_000_000;

/// Cross-thread handle through which node terminals release stream slots.
#[derive(Clone, Default)]
pub struct StreamAnchorBoard {
    shared: Arc<AnchorShared>,
}

#[derive(Default)]
struct AnchorShared {
    state: Mutex<AnchorState>,
    wake: Notify,
}

#[derive(Default)]
struct AnchorState {
    /// In-flight root instance id -> its anchor node id.
    pending: HashMap<String, String>,
    /// Anchors that finished but the source has not yet consumed.
    finished: Vec<(String, i64)>,
}

impl std::fmt::Debug for StreamAnchorBoard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamAnchorBoard").finish_non_exhaustive()
    }
}

impl StreamAnchorBoard {
    /// Construct an empty board.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, AnchorState> {
        // The guarded maps stay consistent across a panic: every critical
        // section is a single insert, remove or drain.
        self.shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Report that `node_id` of root instance `trace_id` reached its terminal
    /// at absolute injected-clock time `at_ns`. Non-anchor nodes are ignored.
    pub fn node_finished(&self, trace_id: &str, node_id: &str, at_ns: i64) {
        let mut state = self.lock();
        if state
            .pending
            .get(trace_id)
            .is_some_and(|anchor| anchor == node_id)
        {
            state.pending.remove(trace_id);
            state.finished.push((trace_id.to_owned(), at_ns));
            drop(state);
            self.shared.wake.notify_one();
        }
    }

    /// Register `trace_id`'s anchor node so that node's terminal releases the
    /// slot its successor waits on.
    ///
    /// Public because the board is the graph crate's own cross-thread seam: the
    /// eagerly lowered [`StreamPacedGraphTraceSource`] and the lazily planned
    /// `generated_agent` source both drive it.
    pub fn watch(&self, trace_id: String, anchor_node_id: String) {
        self.lock().pending.insert(trace_id, anchor_node_id);
    }

    /// Drop a pending watch without releasing the slot.
    pub fn forget(&self, trace_id: &str) {
        self.lock().pending.remove(trace_id);
    }

    /// Consume every anchor reported since the last call.
    pub fn drain(&self) -> Vec<(String, i64)> {
        std::mem::take(&mut self.lock().finished)
    }

    /// Wake one waiter parked in [`Self::wait_for_release`].
    ///
    /// One is enough: a waiter re-reads the board's state when it wakes, and
    /// every waiter that is not woken is still parked on the next anchor.
    pub fn wake(&self) {
        self.shared.wake.notify_one();
    }

    /// Wait until an anchor is reported or a waiter is woken.
    ///
    /// A wake that arrives before this future is first polled is not lost:
    /// `Notify` stores one permit.
    pub async fn wait_for_release(&self) {
        self.shared.wake.notified().await;
    }
}

/// The phase-level stream shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamPacing {
    /// Concurrent stream slots (`C`).
    pub concurrent_streams: usize,
    /// Ramp-up spacing between the first roots of consecutive slots.
    pub startup_interval_ms: u64,
    /// No root starts at or after this offset from the source start.
    pub start_deadline_ms: Option<u64>,
}

/// One root a stream source may start.
#[derive(Clone, Debug)]
pub struct StreamRoot {
    /// This root's position in the full plan order; it decides the slot.
    pub tree_index: u64,
    /// The complete root program, moved out by the source when it emits this
    /// root.
    ///
    /// A root is emitted at most once, so the source takes the program instead
    /// of cloning the whole plan per trace; the cell holds `None` from that
    /// emit onward.
    pub program: RefCell<Option<GraphTraceProgram>>,
    /// This root's own restart delay, applied after its predecessor's anchor.
    pub restart_delay_ms: u64,
    /// Graph node whose terminal releases this root's slot successor.
    pub anchor_node_id: String,
}

#[derive(Clone, Debug)]
struct Slot {
    /// Global slot number, which sets the startup offset.
    number: u64,
    /// Indices into `roots` this slot starts, in plan order.
    queue: std::collections::VecDeque<usize>,
    /// When that root may start; `None` while the predecessor's anchor is pending.
    ready_at_ns: Option<i64>,
    /// Whether the slot will start nothing more.
    is_done: bool,
}

struct StreamState {
    origin_ns: Option<i64>,
    slots: Vec<Slot>,
    /// In-flight root instance id -> slot whose successor it gates.
    gating: HashMap<String, usize>,
    admitted_roots: u64,
    admitted_requests: u64,
}

enum Step {
    /// The admitted program and the root template id it was instanced from.
    Emit(Box<(GraphTraceProgram, String)>),
    Wait(Option<i64>),
    Retry,
    Finished,
}

/// Closed-loop stream source: each slot starts its next root only after the
/// previous root's anchor (root-session final node) settles.
///
/// What this bounds is root-session starts per slot, not traces or requests in
/// flight: background subagent sessions may outlive the anchor, so a slot's
/// previous tree can still be running when its successor starts and traces in
/// flight can exceed `concurrent_streams`. That matches the oracle, which
/// releases the successor on the anchor, not on tree completion.
pub struct StreamPacedGraphTraceSource {
    clock: Rc<dyn Clock>,
    roots: Vec<StreamRoot>,
    pacing: StreamPacing,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    instances: GraphTraceInstanceSequence,
    board: StreamAnchorBoard,
    state: RefCell<StreamState>,
}

impl StreamPacedGraphTraceSource {
    /// Construct a stream source over `roots` in plan order.
    pub fn new(
        clock: Rc<dyn Clock>,
        roots: Vec<StreamRoot>,
        pacing: StreamPacing,
        board: StreamAnchorBoard,
        instances: GraphTraceInstanceSequence,
    ) -> Result<Self, GraphWorkloadError> {
        if pacing.concurrent_streams == 0 {
            return Err(GraphWorkloadError(
                "stream pacing requires at least one concurrent stream".into(),
            ));
        }
        if let Some(root) = roots.iter().find(|root| {
            let program = root.program.borrow();
            match program.as_ref() {
                Some(program) => !program
                    .profiling
                    .graph
                    .nodes
                    .contains_key(&root.anchor_node_id),
                None => true,
            }
        }) {
            let program = root.program.borrow();
            let trace_id = program
                .as_ref()
                .map(|program| program.profiling.trace.id.as_str())
                .unwrap_or("");
            return Err(GraphWorkloadError(format!(
                "stream root {:?} names anchor node {:?} that its graph does not contain",
                trace_id, root.anchor_node_id
            )));
        }
        // A worker group may hold only some slots' roots; each present slot
        // keeps its global number so its startup offset is unchanged.
        let streams = pacing.concurrent_streams as u64;
        let mut by_slot: std::collections::BTreeMap<u64, Vec<(u64, usize)>> =
            std::collections::BTreeMap::new();
        for (position, root) in roots.iter().enumerate() {
            by_slot
                .entry(root.tree_index % streams)
                .or_default()
                .push((root.tree_index, position));
        }
        let slots = by_slot
            .into_iter()
            .map(|(number, mut members)| {
                members.sort_unstable();
                Slot {
                    number,
                    queue: members.into_iter().map(|(_, position)| position).collect(),
                    ready_at_ns: None,
                    is_done: false,
                }
            })
            .collect();
        Ok(Self {
            clock,
            roots,
            pacing,
            session_limit: None,
            request_limit: None,
            instances,
            board,
            state: RefCell::new(StreamState {
                origin_ns: None,
                slots,
                gating: HashMap::new(),
                admitted_roots: 0,
                admitted_requests: 0,
            }),
        })
    }

    /// Cap admitted roots and static requests, as phase stop conditions do.
    pub fn with_limits(mut self, session_limit: Option<u64>, request_limit: Option<u64>) -> Self {
        self.session_limit = session_limit;
        self.request_limit = request_limit;
        self
    }

    fn release(&self, state: &mut StreamState, slot: usize, at_ns: i64) {
        let Some(entry) = state.slots.get_mut(slot) else {
            return;
        };
        if entry.is_done {
            return;
        }
        let Some(root) = entry.queue.front().map(|position| &self.roots[*position]) else {
            entry.is_done = true;
            return;
        };
        let delay = i64::try_from(root.restart_delay_ms)
            .unwrap_or(i64::MAX)
            .saturating_mul(NS_PER_MS);
        entry.ready_at_ns = Some(at_ns.saturating_add(delay));
    }

    fn absorb_anchors(&self, state: &mut StreamState) {
        for (trace_id, at_ns) in self.board.drain() {
            if let Some(slot) = state.gating.remove(&trace_id) {
                self.release(state, slot, at_ns);
            }
        }
    }

    fn step(&self) -> Result<Step, GraphWorkloadError> {
        let now = self.clock.now_ns();
        let mut state = self.state.borrow_mut();
        let origin = match state.origin_ns {
            Some(origin) => origin,
            None => {
                state.origin_ns = Some(now);
                let startup = i64::try_from(self.pacing.startup_interval_ms)
                    .unwrap_or(i64::MAX)
                    .saturating_mul(NS_PER_MS);
                for entry in &mut state.slots {
                    let slot = i64::try_from(entry.number).unwrap_or(i64::MAX);
                    entry.ready_at_ns = Some(now.saturating_add(startup.saturating_mul(slot)));
                }
                now
            }
        };
        self.absorb_anchors(&mut state);
        if self
            .session_limit
            .is_some_and(|limit| state.admitted_roots >= limit)
        {
            return Ok(Step::Finished);
        }
        let candidate = state
            .slots
            .iter()
            .enumerate()
            .filter(|(_, entry)| !entry.is_done)
            .filter_map(|(slot, entry)| entry.ready_at_ns.map(|at| (at, slot)))
            .min();
        let Some((ready_at, slot)) = candidate else {
            let any_gated = state.slots.iter().any(|entry| !entry.is_done);
            return Ok(if any_gated {
                Step::Wait(None)
            } else {
                Step::Finished
            });
        };
        if let Some(deadline_ms) = self.pacing.start_deadline_ms {
            let deadline = origin.saturating_add(
                i64::try_from(deadline_ms)
                    .unwrap_or(i64::MAX)
                    .saturating_mul(NS_PER_MS),
            );
            // A root starts at the later of its eligibility and the instant
            // this turn runs: a turn that wakes late admits at `now`, not at
            // `ready_at`, so both are held to the deadline.
            if ready_at.max(now) >= deadline {
                state.slots[slot].is_done = true;
                return Ok(Step::Retry);
            }
        }
        if ready_at > now {
            return Ok(Step::Wait(Some(ready_at)));
        }
        let Some(root_index) = state.slots[slot].queue.front().copied() else {
            state.slots[slot].is_done = true;
            return Ok(Step::Retry);
        };
        let root = &self.roots[root_index];
        let node_count = root
            .program
            .borrow()
            .as_ref()
            .map_or(0, |program| program.profiling.graph.llm_node_count());
        let requests = u64::try_from(node_count)
            .map_err(|_| GraphWorkloadError("stream root node count exceeds u64".into()))?;
        let reserved = match self.request_limit {
            Some(limit) => requests.min(limit.saturating_sub(state.admitted_requests)),
            None => requests,
        };
        if reserved == 0 && self.request_limit.is_some() {
            return Ok(Step::Finished);
        }
        // The root is emitted at most once, so its program is moved out here
        // rather than cloned; a second emit of the same root is a bug the
        // empty cell turns into an error instead of a silent duplicate.
        let mut program = root.program.borrow_mut().take().ok_or_else(|| {
            GraphWorkloadError(format!(
                "stream root {} was emitted more than once",
                root.tree_index
            ))
        })?;
        let instance = self.instances.take()?;
        let template_id = program.profiling.trace.id.clone();
        let trace_id = self.instances.instance_id(&template_id, instance);
        program.profiling.trace.id = trace_id.clone();
        state.admitted_roots = state.admitted_roots.saturating_add(1);
        state.admitted_requests = state.admitted_requests.saturating_add(reserved);
        let entry = &mut state.slots[slot];
        entry.queue.pop_front();
        entry.ready_at_ns = None;
        entry.is_done = entry.queue.is_empty();
        if !entry.is_done {
            state.gating.insert(trace_id.clone(), slot);
            self.board.watch(trace_id, root.anchor_node_id.clone());
        }
        Ok(Step::Emit(Box::new((program, template_id))))
    }

    fn settle(&self, trace_id: &str) {
        let now = self.clock.now_ns();
        let mut state = self.state.borrow_mut();
        // An anchor reported before the trace finished wins over completion time.
        self.absorb_anchors(&mut state);
        if let Some(slot) = state.gating.remove(trace_id) {
            self.board.forget(trace_id);
            self.release(&mut state, slot, now);
            drop(state);
            self.board.wake();
        }
    }
}

#[async_trait(?Send)]
impl GraphTraceSource for StreamPacedGraphTraceSource {
    async fn next_trace(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        Ok(self
            .next_trace_with_template()
            .await?
            .map(|(program, _template_id)| program))
    }

    /// The emitted trace id carries a per-instance suffix, so the authored
    /// root id is reported here; a wire-capped wrapper maps it to its template.
    async fn next_trace_with_template(
        &self,
    ) -> Result<Option<(GraphTraceProgram, String)>, GraphWorkloadError> {
        loop {
            match self.step()? {
                Step::Emit(emitted) => return Ok(Some(*emitted)),
                Step::Finished => return Ok(None),
                Step::Retry => {}
                Step::Wait(until) => {
                    let woken = self.board.shared.wake.notified();
                    match until {
                        Some(at) => {
                            let sleep = self.clock.clone().sleep_until(at);
                            tokio::select! {
                                () = sleep => {}
                                () = woken => {}
                            }
                        }
                        None => woken.await,
                    }
                }
            }
        }
    }

    fn on_trace_complete(&self, trace_id: &str) {
        self.settle(trace_id);
    }

    fn on_trace_abandoned(&self, trace_id: &str) {
        self.settle(trace_id);
    }

    /// Every state change happens synchronously in `step` before an emit, so a
    /// dropped wait loses nothing; the workload may race it against the phase
    /// stop deadline and cancellation.
    fn is_wait_cancel_safe(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use aiperf_core::clock::sim_clock::SimClock;
    use aiperf_core::model::graph::model::{
        ExecutableGraphNode, GraphRecord, GraphTracePlan, LlmNode, TraceRecord,
    };

    use super::*;

    fn root(index: usize, restart_delay_ms: u64) -> StreamRoot {
        let mut graph = GraphRecord::default();
        Arc::make_mut(&mut graph.nodes).insert(
            "final".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "out".into(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program: Default::default(),
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        StreamRoot {
            tree_index: index as u64,
            program: RefCell::new(Some(GraphTraceProgram::static_graph(GraphTracePlan {
                graph,
                trace: TraceRecord {
                    id: format!("tree-{index}"),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: None,
            }))),
            restart_delay_ms,
            anchor_node_id: "final".into(),
        }
    }

    fn source(
        clock: Rc<SimClock>,
        delays: &[u64],
        pacing: StreamPacing,
    ) -> (Rc<StreamPacedGraphTraceSource>, StreamAnchorBoard) {
        let board = StreamAnchorBoard::new();
        let roots = delays
            .iter()
            .enumerate()
            .map(|(index, delay)| root(index, *delay))
            .collect();
        let source = StreamPacedGraphTraceSource::new(
            clock,
            roots,
            pacing,
            board.clone(),
            GraphTraceInstanceSequence::default(),
        )
        .unwrap();
        (Rc::new(source), board)
    }

    fn template(program: &GraphTraceProgram) -> String {
        program
            .profiling
            .trace
            .id
            .split("::")
            .next()
            .unwrap()
            .to_owned()
    }

    /// Startup spacing, slot mapping, anchor-relative restart delays, and the
    /// start deadline, all on the virtual clock.
    #[test]
    fn streams_start_on_startup_spacing_and_restart_after_anchor() {
        let clock = Rc::new(SimClock::new());
        let (source, board) = source(
            clock.clone(),
            &[0, 0, 300, 50, 10],
            StreamPacing {
                concurrent_streams: 2,
                startup_interval_ms: 100,
                start_deadline_ms: Some(1_000),
            },
        );
        let starts = Rc::new(RefCell::new(Vec::new()));
        let recorded = starts.clone();
        let driver_clock = clock.clone();
        let outcome = aiperf_core::clock::drive_sim(clock.clone(), move |_| async move {
            let origin = driver_clock.now_ns();
            let at = |clock: &SimClock| (clock.now_ns() - origin) / NS_PER_MS;
            // Tree 0 (slot 0) at 0 ms, tree 1 (slot 1) at 100 ms.
            let first = source.next_trace().await.unwrap().unwrap();
            recorded
                .borrow_mut()
                .push((template(&first), at(&driver_clock)));
            let second = source.next_trace().await.unwrap().unwrap();
            recorded
                .borrow_mut()
                .push((template(&second), at(&driver_clock)));
            // Tree 0's anchor finishes at 150 ms; the trace itself ends later.
            let board_clock = driver_clock.clone();
            let board_task = board.clone();
            let first_id = first.profiling.trace.id.clone();
            let second_id = second.profiling.trace.id.clone();
            let completing = source.clone();
            tokio::task::spawn_local(async move {
                board_clock.clone().sleep(50 * NS_PER_MS).await;
                board_task.node_finished(&first_id, "final", board_clock.now_ns());
                board_clock.clone().sleep(500 * NS_PER_MS).await;
                completing.on_trace_complete(&first_id);
                // Tree 1's anchor is never reported: completion releases it.
                completing.on_trace_complete(&second_id);
            });
            // Tree 2 (slot 0) waits its own 300 ms after the 150 ms anchor.
            let third = source.next_trace().await.unwrap().unwrap();
            recorded
                .borrow_mut()
                .push((template(&third), at(&driver_clock)));
            // Tree 3 (slot 1) starts 50 ms after tree 1 completes at 650 ms.
            let fourth = source.next_trace().await.unwrap().unwrap();
            recorded
                .borrow_mut()
                .push((template(&fourth), at(&driver_clock)));
            // Tree 4 (slot 0) is gated on tree 2, which completes at 1_200 ms:
            // its 1_210 ms start is past the 1_000 ms deadline.
            let late_clock = driver_clock.clone();
            let late = source.clone();
            let third_id = third.profiling.trace.id.clone();
            tokio::task::spawn_local(async move {
                // Spawned at 700 ms, so tree 2 completes at 1_200 ms.
                late_clock.clone().sleep(500 * NS_PER_MS).await;
                late.on_trace_complete(&third_id);
            });
            assert!(source.next_trace().await.unwrap().is_none());
            recorded
                .borrow_mut()
                .push(("finished".into(), at(&driver_clock)));
        });
        assert!(!outcome.deadlocked);
        assert_eq!(
            starts.borrow().as_slice(),
            &[
                ("tree-0".to_owned(), 0),
                ("tree-1".to_owned(), 100),
                ("tree-2".to_owned(), 450),
                ("tree-3".to_owned(), 700),
                ("finished".to_owned(), 1_200),
            ]
        );
    }

    /// A root eligible before the start deadline but reached only after it —
    /// a late wake, or a caller that asks after the deadline — is not started:
    /// the deadline holds the actual admission instant, not the eligibility.
    #[test]
    fn a_root_reached_after_the_start_deadline_is_not_started() {
        let clock = Rc::new(SimClock::new());
        let (source, _board) = source(
            clock.clone(),
            &[0, 0],
            StreamPacing {
                concurrent_streams: 2,
                startup_interval_ms: 5,
                start_deadline_ms: Some(10),
            },
        );
        let starts = Rc::new(RefCell::new(Vec::new()));
        let recorded = starts.clone();
        let driver_clock = clock.clone();
        let outcome = aiperf_core::clock::drive_sim(clock.clone(), move |_| async move {
            let origin = driver_clock.now_ns();
            // Tree 0 (slot 0) starts at 0 ms.
            let first = source.next_trace().await.unwrap().unwrap();
            recorded.borrow_mut().push(template(&first));
            // Tree 1 (slot 1) is eligible at 5 ms, inside the 10 ms deadline,
            // but the caller only asks at 11 ms.
            driver_clock.clone().sleep(11 * NS_PER_MS).await;
            assert_eq!((driver_clock.now_ns() - origin) / NS_PER_MS, 11);
            assert!(source.next_trace().await.unwrap().is_none());
        });
        assert!(!outcome.deadlocked);
        assert_eq!(starts.borrow().as_slice(), &["tree-0".to_owned()]);
    }

    /// The emitted trace id is instanced, but the reported template is the
    /// authored root id a wire-capped wrapper keys its inventory on.
    #[test]
    fn the_reported_template_is_the_authored_root_id() {
        let clock = Rc::new(SimClock::new());
        let (source, _board) = source(
            clock.clone(),
            &[0, 0],
            StreamPacing {
                concurrent_streams: 2,
                startup_interval_ms: 0,
                start_deadline_ms: None,
            },
        );
        let seen = Rc::new(RefCell::new(Vec::new()));
        let recorded = seen.clone();
        let outcome = aiperf_core::clock::drive_sim(clock, move |_| async move {
            while let Some((program, template_id)) =
                source.next_trace_with_template().await.unwrap()
            {
                assert_ne!(program.profiling.trace.id, template_id);
                recorded.borrow_mut().push(template_id);
            }
        });
        assert!(!outcome.deadlocked);
        assert_eq!(seen.borrow().as_slice(), &["tree-0", "tree-1"]);
    }

    #[test]
    fn a_session_limit_caps_admission_and_an_unknown_anchor_is_refused() {
        let clock = Rc::new(SimClock::new());
        let (source, _board) = source(
            clock.clone(),
            &[0, 0, 0],
            StreamPacing {
                concurrent_streams: 3,
                startup_interval_ms: 0,
                start_deadline_ms: None,
            },
        );
        let source = Rc::new(
            Rc::try_unwrap(source)
                .ok()
                .unwrap()
                .with_limits(Some(2), None),
        );
        let seen = Rc::new(RefCell::new(Vec::new()));
        let recorded = seen.clone();
        let outcome = aiperf_core::clock::drive_sim(clock.clone(), move |_| async move {
            while let Some(program) = source.next_trace().await.unwrap() {
                recorded.borrow_mut().push(template(&program));
            }
        });
        assert!(!outcome.deadlocked);
        assert_eq!(seen.borrow().as_slice(), &["tree-0", "tree-1"]);

        let mut bad = root(0, 0);
        bad.anchor_node_id = "missing".into();
        let error = StreamPacedGraphTraceSource::new(
            clock,
            vec![bad],
            StreamPacing {
                concurrent_streams: 1,
                startup_interval_ms: 0,
                start_deadline_ms: None,
            },
            StreamAnchorBoard::new(),
            GraphTraceInstanceSequence::default(),
        )
        .err()
        .unwrap();
        assert!(error.0.contains("missing"), "{}", error.0);
    }
}
