// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The controller's single credit-issuing loop.
//!
//! [`super::router`] decides *where* a credit goes and
//! [`super::transport`] carries it; this module decides *whether and
//! when the next one is issued at all*. It is the piece
//! [`ControllerCreditRouter`](super::router::ControllerCreditRouter)'s
//! own documentation names it as: "the controller-side issuer loop
//! (conversation cursor, phase pacing, concurrency admission) that drives
//! this router".
//!
//! [`ControllerCreditIssuer`] is the run's one issuer, and it is deliberately
//! the *only* thing that advances run state. It:
//!
//! - waits for worker groups to report their credit lanes up
//!   ([`Self::await_worker_groups`](ControllerCreditIssuer::await_worker_groups));
//! - walks a [`ConversationCursor`] for the identity of each unit of work;
//! - paces admission per [`IssuerPhase`] — a request/session/duration bound, an
//!   in-flight concurrency cap, a prefill-concurrency gate, and an arrival
//!   process ([`ArrivalShape`]: the fixed grid, or a seeded Poisson/Gamma
//!   renewal process) — against the injected [`Clock`], never a wall-clock
//!   read;
//! - places each unit through the run's one
//!   [`ControllerCreditDispatcher`] and therefore through the real
//!   Python-parity sticky router;
//! - applies every inbound event, releasing a concurrency slot and a
//!   conversation's next turn on each terminal return;
//! - optionally evicts worker groups that have gone silent, so a lost group
//!   cannot strand the run's in-flight accounting forever.
//!
//! # One loop, one owner
//!
//! Everything here is `&mut self` on one task. That is not incidental:
//! `RouterState` is synchronous and lock-free by contract (see
//! [`super::router`]'s module documentation), the credit-id allocator and
//! per-destination sequence counters are plain counters, and the in-flight
//! ledger below is a plain map. Splitting issuance and event application across
//! tasks would require synchronizing all four.
//!
//! # What this module deliberately does not do
//!
//! It does not own a dataset. [`ConversationCursor`] is the seam a
//! controller-side corpus walk plugs into; the implementation shipped here,
//! [`CorpusConversationCursor`], walks a corpus of known size with real
//! per-conversation turn counts projected from that corpus by
//! [`activation`](super::activation), drawing each new session's
//! conversation from the run's one replayed sampler
//! ([`super::corpus_draw`]) — but it reads no dataset file.
//!
//! It does own time-varying admission: a phase's `concurrency_ramp`,
//! `prefill_ramp`, `rate_ramp`, and `rate_series` are driven by the same
//! `aiperf_workloads::timing` drivers the local scheduled path spawns, over `PhaseActuators`'
//! shared state that the issue loop re-reads on every pass. `adaptive_scale` is
//! driven over that same shared state, by an unmodified
//! `aiperf_workloads::adaptive` controller whose feedback is the bounded periodic
//! window report worker groups ship on the credit lane
//! ([`AdaptiveWindowReport`](super::protocol::AdaptiveWindowReport)) —
//! see `ControllerWindowSampler` for how N groups' reports merge into the one
//! window it assesses.
//!
//! [`crate::distributed::controller::run_distributed`] drives this loop concurrently with its
//! terminal-partition collect loop whenever
//! [`activation`](super::activation) admits controller-owned
//! routing for the run. That module owns the boundary of what the issuer can
//! express, and refuses anything outside it before a worker group is launched.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;

use aiperf_core::clock::{Clock, UtcMonotonicAnchor};
use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use aiperf_core::rng::RngRoot;
use aiperf_workloads::adaptive::window::{RequestSample, WindowSampler, WindowStats};
use aiperf_workloads::adaptive::{
    AdaptiveControlVariable, AdaptiveError, AdaptiveRunConfig, AdaptiveScale, ControlActuator,
    ControlSnapshot, IntervalGenerator, SharedWindowSampler, build_adaptive_scale,
    control_variable_name, make_interval_generator,
};
use aiperf_workloads::routing::events::{CreditReturnEvent, CreditReturnKind};
use aiperf_workloads::routing::ids::{CorrelationId, CreditId};
use aiperf_workloads::timing::rate_series::{RateSeriesDriver, RateSeriesSchedule};
use aiperf_workloads::timing::{
    RATE_RAMP_UPDATE_INTERVAL_NS, RampCurve, RampDriver, RampHandle, RamperConfig, ramp_strategy,
};

use super::super::corpus_draw::{PositionDraw, SharedConversationDraw};
use super::super::user_centric_cursor::{ControllerUserPool, UserCentricShape};
use super::protocol::flow::CreditPeerPlan;
use super::protocol::{ShutdownReason, WorkerGroupCreditEvent, WorkerGroupCreditFrame};
use super::router::{CreditEventOutcome, CreditRouterError, IssueCredit};
use super::transport::{
    ControllerCreditDispatcher, CreditCommandSink, CreditEventSource, CreditTransportError,
};

mod agentic;
#[cfg(test)]
mod cache_bust_tests;
mod census;
#[cfg(test)]
pub(crate) mod liveness_recovery_tests;

/// Error driving the controller's issue loop.
#[derive(Debug, thiserror::Error)]
pub enum CreditIssuerError {
    /// The credit lane failed, or refused a frame in a way that is not
    /// attributable to one sender.
    #[error(transparent)]
    Transport(#[from] CreditTransportError),
    /// The inbound lane closed while the run still had work outstanding. Every
    /// worker group's end is gone, so no in-flight credit can ever terminate.
    #[error(
        "the credit event lane closed with {outstanding} credit(s) still in flight and \
         {remaining} unissued"
    )]
    LaneClosed {
        /// Credits dispatched but never terminated.
        outstanding: usize,
        /// Credits the phase budget still owed.
        remaining: u64,
    },
    /// No worker group is registered any more, so nothing can execute the rest
    /// of the run and nothing inbound can change that.
    #[error("no worker group remains registered with {remaining} credit(s) still to issue")]
    NoWorkerGroups {
        /// Credits the phase budget still owed.
        remaining: u64,
    },
    /// A phase's time-varying actuator (a ramp or a rate series) could not be
    /// constructed, so the phase cannot be issued as authored. Admission
    /// ([`super::activation`]) rejects the shapes it can see statically;
    /// this is the residual it cannot, such as a curve whose start/target pair
    /// is not representable.
    #[error("phase actuator is not constructible: {0}")]
    Actuator(String),
    /// Cancellation is a terminal outcome, not an actuator construction fault.
    #[error("run cancelled")]
    Cancelled,
    /// The controller closed the warmup gate before acknowledging every group.
    #[error("server-metrics warmup barrier closed before acknowledgement: {0}")]
    BarrierClosed(String),
    /// The conversation source failed while binding a new session.
    #[error("controller conversation source failed: {0}")]
    CursorSource(#[source] anyhow::Error),
    /// Repeated silence is insufficient proof to reclaim autonomous authority.
    #[error(
        "worker group {worker_group_id} repeatedly silent with unresolved lease authority ({live} live credits); no proven process death or fenced settlement, authority retained"
    )]
    UnresolvedLeaseAuthority {
        /// Suspected member, never certified dead by this error.
        worker_group_id: u32,
        /// Exact authority retained across every live lease.
        live: u64,
    },
    /// The router accepted a terminal, but supplemental lease accounting could
    /// not settle it. Cursor settlement is complete; lease authority is retained.
    #[error(
        "accepted terminal for {credit:?} failed lease accounting: {error}; unresolved lease authority retained"
    )]
    LeaseSettlement {
        /// Exact credit whose terminal the router already accepted.
        credit: CreditId,
        /// Lease accounting refusal, never a reason to replay the terminal.
        #[source]
        error: super::lease::LeaseError,
    },
    /// An authenticated event named a phase or local slot outside the admitted
    /// peer plan. The peer's declared shape is immutable for the run, so this
    /// is an integrity fault, not congestion.
    #[error("worker group {worker_group_id} reported {detail} outside its admitted peer plan")]
    OutsideAdmittedPlan {
        /// The worker group whose event fell outside the plan.
        worker_group_id: u32,
        /// Which bound the event violated.
        detail: String,
    },
    /// The controller's agentic driver and the lowered phase list disagreed
    /// about which phase a node belongs to, so no node can be attributed.
    #[error("controller agentic replay driver fault: {0}")]
    AgenticDriver(String),
    /// A worker group refused a controller-routed agentic replay node it could
    /// not rebuild exactly. The run fails with the group's own cause.
    #[error("worker group {worker_group_id} refused agentic replay node credit {credit}: {reason}")]
    AgenticNodeRefused {
        /// The refusing worker group.
        worker_group_id: u32,
        /// The refused credit.
        credit: u64,
        /// The worker group's cause.
        reason: String,
    },
    /// Worker groups did not all report their credit lanes up in time.
    #[error(
        "only {registered} of {expected} worker groups reported their credit lanes up before \
         the registration deadline; worker group id(s) that never registered: {missing:?}"
    )]
    RegistrationIncomplete {
        /// Groups that did report.
        registered: u32,
        /// Groups the controller topology expects.
        expected: u32,
        /// Ids of the expected groups that never reported, in ascending order.
        missing: Vec<u32>,
    },
}

/// One unit of work the controller has decided to execute, before it has a
/// credit id or a placement.
///
/// Identity only, exactly like the [`CreditDispatch`](super::protocol::CreditDispatch)
/// it becomes: the worker group builds the request body from its own dataset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlannedCredit {
    /// Source-resolved marker retained across retries and continuation credits.
    pub cache_bust: Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
    /// Routing key for this turn. Sticky binding and eviction are keyed on it,
    /// so two *draws* of the same corpus conversation must not share one.
    pub x_correlation_id: CorrelationId,
    /// Which conversation in the corpus this session is executing.
    pub conversation_index: u64,
    /// Zero-based turn within that conversation.
    pub turn_index: u32,
    /// Whether this is the conversation's final turn — the router's sticky
    /// eviction trigger.
    pub is_final_turn: bool,
    /// The agentic replay node this unit of work is, when the controller's
    /// agentic driver planned it; `None` for every corpus-cursor credit.
    pub agentic:
        Option<Box<aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity>>,
    /// The graph loop lane instance this unit of work is, when the
    /// controller's graph loop cursor planned it; `None` otherwise.
    pub graph_loop:
        Option<aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstance>,
}

/// The controller's "what to issue next" seam.
///
/// Implementations own conversation selection and multi-turn sequencing. They
/// own no pacing and no placement: [`ControllerCreditIssuer`] decides *when* to
/// ask and the router decides *where* the answer goes.
pub trait ConversationCursor {
    /// The next unit of work that is ready to issue right now, or `None` when
    /// nothing is ready.
    ///
    /// `None` does not mean exhausted: a cursor whose remaining work is all
    /// continuations of in-flight turns answers `None` until one of them
    /// settles. [`Self::may_yield_after_a_settlement`] distinguishes the two.
    ///
    /// `admission` is the issuer's phase policy, not a hint: a cursor that
    /// mints a new session while [`CursorAdmission::new_sessions`] is `false`
    /// breaks the phase's session bound, because the issuer has no way to put
    /// the credit back without disordering the continuations queued behind it.
    fn next_credit(
        &mut self,
        admission: CursorAdmission,
    ) -> Result<Option<PlannedCredit>, CreditIssuerError>;

    /// Draw one new root without dequeuing released continuations. Ordinary
    /// request-rate issuance retains this lookahead across skipped arrival slots.
    /// Cursors with their own arrival policy do not supply rate-loop lookahead.
    fn next_new_session(&mut self) -> Result<Option<PlannedCredit>, CreditIssuerError> {
        Ok(None)
    }

    /// Give back a credit the issuer drew but could not place, so the next draw
    /// returns it unchanged. Never called with a credit that reached the wire.
    fn return_unplaced(&mut self, credit: PlannedCredit);

    /// The issuer placed `issued` under `phase_credit_index` on worker group
    /// `worker_group_id`. Only a cursor whose later work names an earlier
    /// credit's index (the graph loop's first replay continuing its primer) or
    /// whose reports must come from the group that ran the work needs it.
    fn on_issued(&mut self, issued: &PlannedCredit, phase_credit_index: u64, worker_group_id: u32) {
        let _ = (issued, phase_credit_index, worker_group_id);
    }

    /// Apply one terminal return.
    ///
    /// Every ordinary strategy continues a conversation after a non-normal
    /// terminal: the Python callback handler always calls the strategy's
    /// `handle_credit_return`, and fixed schedule, request rate and
    /// user-centric rate all ignore the error it carries. The executing worker
    /// parks that continuation from the authored dataset content, so a cursor
    /// may release the next turn for any kind a live worker reports. What ends
    /// a conversation is the final turn, a truncation-ended session, or a
    /// [`CreditReturnKind::WorkerLoss`] whose parked continuation died with
    /// its incarnation — never an ordinary failed or cancelled turn. The
    /// issuer also reports a credit the worker refused before issuing it,
    /// which parked no continuation, as `WorkerLoss`.
    fn on_settled(&mut self, settled: &PlannedCredit, kind: CreditReturnKind);

    /// Apply one terminal return together with what the executing side
    /// reported beyond its kind (context overflow, completion-error evidence,
    /// and truncation retirement). A cursor whose planner reacts to the
    /// response evidence (the agentic relay) or whose non-normal return still
    /// schedules a continuation (the fixed schedule) needs an override.
    ///
    /// Truncation retires the session without releasing a next turn while
    /// preserving the terminal's `Normal` accounting. A cursor that would
    /// otherwise continue a `Normal` return must therefore override this to
    /// end the conversation; the default forwards the reported kind unchanged.
    fn on_settled_with_detail(
        &mut self,
        settled: &PlannedCredit,
        kind: CreditReturnKind,
        _detail: aiperf_workloads::routing::events::ReturnDetail,
    ) {
        self.on_settled(settled, kind);
    }

    /// Drop continuations a settlement released but no credit issued, at the
    /// start of a phase. Worker groups hold per-phase state, so a continuation
    /// that outlived its phase's stop bound has no parked turn to run. Returns
    /// each discarded continuation's session so the caller can release its
    /// router binding. A cursor that owns its own phase-scoped population needs
    /// no override.
    fn discard_released_continuations(&mut self) -> Vec<CorrelationId> {
        Vec::new()
    }

    /// Authored turns this cursor will never issue after `settled` ends its
    /// conversation on truncation. Cursors own this geometry because virtual
    /// user histories can shorten a corpus conversation's original turn count.
    fn turns_skipped_on_truncation(&self, settled: &PlannedCredit) -> u64 {
        let _ = settled;
        0
    }

    /// Whether a later settlement could still make [`Self::next_credit`]
    /// answer `Some`. `false` means the cursor is exhausted for good.
    fn may_yield_after_a_settlement(&self) -> bool;

    /// When this cursor's next work becomes ready, if readiness is a function of
    /// *time* rather than only of settlements.
    ///
    /// The default `None` is the contract every rate-paced cursor wants: its
    /// readiness depends on settlements alone, and the issuer's own
    /// `PhasePacer` owns arrival timing. A cursor that returns `Some` is
    /// telling the issuer "I owe work at this instant even if nothing settles
    /// and nothing is in flight" — which is exactly the state a `user_centric`
    /// phase sits in between a user's turns, and the one case where the issue
    /// loop would otherwise conclude the phase had ended.
    ///
    /// Only work admissible under `admission` counts, so a session-bounded phase
    /// that may no longer start users does not report a spawn slot it would
    /// refuse to act on and spin against.
    fn ready_at_ns(&self, admission: CursorAdmission) -> Option<i64> {
        let _ = admission;
        None
    }
}

/// What the issuer will accept from the cursor on one draw.
///
/// The split mirrors `aiperf_workloads::timing::stop::StopCondition`'s `can_send_any`
/// versus `can_start_new_session`: a session-bounded phase stops *starting*
/// sessions at its bound while every already-started session still runs to its
/// authored turn count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CursorAdmission {
    /// Whether the cursor may mint a new session (a turn-zero credit). When
    /// `false`, only continuations of already-started sessions may be yielded.
    pub new_sessions: bool,
}

impl CursorAdmission {
    /// Admit anything the cursor has, which is what an unbounded-session phase
    /// asks for.
    pub const ANY: Self = Self { new_sessions: true };
}

/// How many turns each conversation the cursor can name will execute.
///
/// Two shapes rather than one vector because the uniform case is the common one
/// and its corpus can be far larger than any run will draw from: materializing
/// a million-entry vector of the same number to express "every conversation has
/// one turn" would be pure waste.
pub enum CorpusTurnCounts {
    /// Every conversation executes the same number of turns.
    Uniform {
        /// Conversations the cursor may address.
        conversations: u64,
        /// Turns each of them executes.
        turns: u32,
    },
    /// Turn count per conversation index, as the corpus actually authored it.
    PerConversation(Vec<u32>),
}

impl CorpusTurnCounts {
    /// A corpus of `conversations` conversations of `turns` turns each.
    #[must_use]
    pub fn uniform(conversations: u64, turns: u32) -> Self {
        Self::Uniform {
            conversations,
            turns,
        }
    }

    /// A corpus whose conversation at absolute draw position `i` executes
    /// `counts[i]` turns.
    #[must_use]
    pub fn per_conversation(counts: Vec<u32>) -> Self {
        Self::PerConversation(counts)
    }

    /// Conversations the cursor may address. Never zero: a zero-conversation
    /// cursor can never yield work, which would present as a run that hangs on
    /// a settlement that cannot arrive.
    pub fn conversations(&self) -> u64 {
        match self {
            Self::Uniform { conversations, .. } => *conversations,
            Self::PerConversation(counts) => counts.len() as u64,
        }
        .max(1)
    }

    /// Turns conversation `index` executes. Never zero, for the same reason.
    pub fn turns_at(&self, index: u64) -> u32 {
        match self {
            Self::Uniform { turns, .. } => *turns,
            Self::PerConversation(counts) => usize::try_from(index)
                .ok()
                .and_then(|index| counts.get(index).copied())
                .unwrap_or(1),
        }
        .max(1)
    }
}

/// The corpus a controller's cursors address: each conversation's turn count,
/// and the run's one shared draw stream naming which conversation each new
/// session executes.
#[derive(Clone)]
pub struct ControllerCorpus {
    /// Turn count per sampleable-corpus index.
    pub turns: Rc<CorpusTurnCounts>,
    /// The run's one conversation draw.
    pub draw: SharedConversationDraw,
    markers: Option<aiperf_workloads::multiturn::cache_bust::RunScopedMarkers>,
    conversation_ids: Rc<[String]>,
}

impl ControllerCorpus {
    /// Bind turn geometry and the run's shared sampler without a marker policy.
    pub fn new(turns: Rc<CorpusTurnCounts>, draw: SharedConversationDraw) -> Self {
        Self {
            turns,
            draw,
            markers: None,
            conversation_ids: Rc::from([]),
        }
    }

    /// Configure the run's one singleton mint from admitted ordinary corpus facts.
    pub fn with_cache_bust(
        mut self,
        facts: Option<&crate::kernel::distributed_hooks::DistributedCacheBustFacts>,
    ) -> Result<Self, CreditIssuerError> {
        if let Some(facts) = facts {
            if u64::try_from(facts.conversation_ids.len()).ok() != Some(self.turns.conversations())
            {
                return Err(CreditIssuerError::CursorSource(anyhow::anyhow!(
                    "controller marker ids do not match the admitted corpus"
                )));
            }
            self.conversation_ids = Rc::from(facts.conversation_ids.clone());
            self.markers = Some(
                aiperf_workloads::multiturn::cache_bust::RunScopedMarkers::new(
                    facts.benchmark_id.clone(),
                    facts.target,
                    None,
                ),
            );
        }
        Ok(self)
    }

    /// Mint the cache-bust marker for one admitted conversation.
    ///
    /// `Ok(None)` means this corpus carries no marker policy, which is not an
    /// error: the run simply has no marker to send. An index outside the
    /// admitted corpus is an error, because the caller asked for a conversation
    /// this run never admitted.
    pub(in crate::distributed) fn mint_marker(
        &self,
        conversation_index: u64,
    ) -> Result<Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>, CreditIssuerError>
    {
        let Some(markers) = &self.markers else {
            return Ok(None);
        };
        let conversation_id = usize::try_from(conversation_index)
            .ok()
            .and_then(|index| self.conversation_ids.get(index))
            .ok_or_else(|| {
                CreditIssuerError::CursorSource(anyhow::anyhow!(
                    "controller marker index is outside the admitted corpus"
                ))
            })?;
        // Generated controller sessions retain markers in their planned credits,
        // not in the caller-id ledger used by authored fixed-schedule roots.
        markers
            .mint(conversation_id, None, None)
            .map_err(CreditIssuerError::CursorSource)
    }

    pub(super) fn marker_allocator(
        &self,
    ) -> Option<aiperf_workloads::multiturn::cache_bust::RunScopedMarkers> {
        self.markers.clone()
    }

    /// `turns`, drawn in corpus order.
    #[must_use]
    pub fn in_order(turns: CorpusTurnCounts) -> Self {
        let draw: SharedConversationDraw =
            Rc::new(RefCell::new(PositionDraw::new(turns.conversations())));
        Self::new(Rc::new(turns), draw)
    }
}

/// The run-wide corpus walk over real per-conversation turn counts.
///
/// Each new session draws its conversation from the run's shared
/// [`ConversationDraw`](super::corpus_draw::ConversationDraw) — corpus order
/// for `sequential`, the replayed seeded sampler for `shuffle`/`random` — and
/// is stamped with its own session identity, so a second draw of the same
/// conversation is a distinct routing key rather than a collision with the
/// first one's sticky binding. A conversation's turn `n + 1` becomes available
/// only once turn `n` returns normally, and its final turn is marked from *that
/// conversation's* own turn count — so conversation 7 can be a three-turn
/// session while conversation 8 is a one-turn one.
///
/// It holds no dataset: it reads no file and materializes no conversation
/// content. The only thing it needs from the corpus is the turn-count vector
/// the controller projected from it
/// ([`crate::kernel::distributed_hooks::DistributedCorpusFacts`]), indexed by
/// the same sampleable-corpus index the credit carries as
/// `conversation_index` and a worker group resolves — so the cursor and the
/// executing group agree on a conversation's length without exchanging
/// anything about it.
pub struct CorpusConversationCursor {
    corpus: ControllerCorpus,
    /// Monotonic session ordinal: the session identity suffix.
    next_session: u64,
    /// Continuations released by settlements, in release order.
    released: VecDeque<PlannedCredit>,
}

impl CorpusConversationCursor {
    /// A corpus-order cursor over `conversation_count` conversations of
    /// `turns_per_conversation` turns each.
    ///
    /// Both are clamped to at least one: a zero-conversation or zero-turn
    /// cursor can never yield work, which would present as a run that hangs
    /// waiting for a settlement that cannot arrive.
    #[must_use]
    pub fn uniform(conversation_count: u64, turns_per_conversation: u32) -> Self {
        Self::over(ControllerCorpus::in_order(CorpusTurnCounts::uniform(
            conversation_count,
            turns_per_conversation,
        )))
    }

    /// A corpus-order cursor over a corpus whose conversations have the turn
    /// counts in `turns_by_conversation`.
    ///
    /// An empty vector degrades to a single one-turn conversation rather than
    /// yielding nothing, for the same no-hang reason as above; callers admit
    /// on a positive corpus capacity before building this.
    #[must_use]
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_turn_counts(turns_by_conversation: Vec<u32>) -> Self {
        Self::over(ControllerCorpus::in_order(
            CorpusTurnCounts::per_conversation(turns_by_conversation),
        ))
    }

    /// A cursor over `corpus`, drawing each new session's conversation from
    /// the run's shared draw stream.
    #[must_use]
    pub fn over(corpus: ControllerCorpus) -> Self {
        Self {
            corpus,
            next_session: 0,
            released: VecDeque::new(),
        }
    }

    fn session_id(session: u64) -> CorrelationId {
        CorrelationId::from(format!("session-{session}"))
    }
}

impl ConversationCursor for CorpusConversationCursor {
    fn next_credit(
        &mut self,
        admission: CursorAdmission,
    ) -> Result<Option<PlannedCredit>, CreditIssuerError> {
        if let Some(released) = self.released.pop_front() {
            return Ok(Some(released));
        }
        if !admission.new_sessions {
            return Ok(None);
        }
        self.next_new_session()
    }

    fn next_new_session(&mut self) -> Result<Option<PlannedCredit>, CreditIssuerError> {
        let session = self.next_session;
        self.next_session += 1;
        let conversation_index = self.corpus.draw.borrow_mut().next_conversation();
        let cache_bust = self.corpus.mint_marker(conversation_index)?;
        Ok(Some(PlannedCredit {
            cache_bust,
            x_correlation_id: Self::session_id(session),
            conversation_index,
            turn_index: 0,
            is_final_turn: self.corpus.turns.turns_at(conversation_index) == 1,
            agentic: None,
            graph_loop: None,
        }))
    }

    fn return_unplaced(&mut self, credit: PlannedCredit) {
        self.released.push_front(credit);
    }

    fn discard_released_continuations(&mut self) -> Vec<CorrelationId> {
        self.released
            .drain(..)
            .map(|credit| credit.x_correlation_id)
            .collect()
    }

    fn on_settled(&mut self, settled: &PlannedCredit, kind: CreditReturnKind) {
        // A worker loss strands the continuation in the fenced incarnation, so
        // there is nothing for a replacement group to execute.
        if settled.is_final_turn || kind == CreditReturnKind::WorkerLoss {
            return;
        }
        // This conversation's own length, not a run-wide one: a corpus mixing
        // one-turn and five-turn conversations releases continuations for the
        // latter and stops at turn 0 for the former, from the same rule.
        let turns = self.corpus.turns.turns_at(settled.conversation_index);
        let next_turn = settled.turn_index + 1;
        if next_turn >= turns {
            return;
        }
        // The session identity is preserved across turns; that is exactly what
        // makes the router's sticky binding hold the conversation on one worker
        // group for its whole lifetime.
        self.released.push_back(PlannedCredit {
            cache_bust: settled.cache_bust.clone(),
            x_correlation_id: settled.x_correlation_id.clone(),
            conversation_index: settled.conversation_index,
            turn_index: next_turn,
            is_final_turn: next_turn + 1 == turns,
            agentic: None,
            graph_loop: None,
        });
    }

    fn turns_skipped_on_truncation(&self, settled: &PlannedCredit) -> u64 {
        u64::from(
            self.corpus
                .turns
                .turns_at(settled.conversation_index)
                .saturating_sub(settled.turn_index + 1),
        )
    }

    /// A truncation-ended session releases no continuation: the oracle's
    /// endpoint-exact output-cap signal ends the conversation, and the
    /// issuer's retirement accounting already released its session slot.
    fn on_settled_with_detail(
        &mut self,
        settled: &PlannedCredit,
        kind: CreditReturnKind,
        detail: aiperf_workloads::routing::events::ReturnDetail,
    ) {
        if detail.end_conversation_on_truncation {
            return;
        }
        self.on_settled(settled, kind);
    }

    fn may_yield_after_a_settlement(&self) -> bool {
        // An unbounded corpus walk always has another first turn available, so
        // this cursor is never exhausted; the phase budget is what stops it.
        true
    }
}

/// One phase's admission policy for the controller's issuer.
///
/// It makes the whole run's worker *groups* jointly exact, because there is a
/// single issuer above them holding the entire authored budget.
/// One authored ramp, as the controller's issuer models it.
///
/// Deliberately not the authored DTO: the issuer takes the two things a
/// [`aiperf_workloads::timing::RampDriver`] needs (how long, and which curve) plus the
/// actuator-local RNG root the curve draws from, so nothing about
/// configuration parsing reaches the issue loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IssuerRamp {
    /// Ramp duration in seconds, as authored. Kept in seconds rather than
    /// nanoseconds because [`RamperConfig::from_seconds`] is what the local
    /// scheduled path calls, and converting here first would introduce a second
    /// rounding of the same quantity.
    pub duration_seconds: f64,
    /// Which curve to follow.
    pub curve: RampCurve,
    /// The run root; a stochastic curve derives the oracle's
    /// `timing.ramp.poisson` stream beneath it. Only a stochastic curve reads it.
    pub rng_root: RngRoot,
}

/// What must finish before this phase can release its successor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DrainRequirement {
    /// Issuance is sufficient; terminal credit ownership may overlap.
    None,
    /// The graph successor consumes a finalized predecessor frontier.
    Payload,
    /// Warmup or assessment finalization requires synchronous terminal drain.
    Barrier,
}

/// Run-global admission and handoff policy for one authored phase.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IssuerPhase {
    /// Authored phase name used by its server-metrics warmup gate.
    pub name: String,
    /// Whether this phase must complete the all-group server-metrics warmup barrier.
    pub is_warmup: bool,
    /// Outbound handoff lowered from the successor's incoming `seamless` flag.
    pub seamless_to_next: bool,
    /// Whether this phase contributes to the run-level truncation counters.
    /// Warmup retirements still release admission but are not reported.
    pub profiling: bool,
    /// Graph work authority; absent for ordinary scheduled or agent sessions.
    pub graph_mode: Option<super::super::graph_phase_control::GraphPhaseMode>,
    /// Owned run artifact root receiving graph directive status sidecars.
    pub graph_artifact_dir: Option<std::path::PathBuf>,
    /// Total credits this phase issues. `None` issues until another bound stops
    /// it, or until the cursor stops yielding work.
    pub requests: Option<u64>,
    /// Distinct sessions this phase may *start*. Continuation turns of an
    /// already-started session are always admitted, exactly as the local
    /// scheduled path's `SessionCount` stop condition splits `can_send_any` from
    /// `can_start_new_session` (`aiperf_workloads::timing::stop::SessionCount`).
    pub sessions: Option<u64>,
    /// Realign and announce one full pass at this phase's start.
    pub full_pass: Option<String>,
    /// Wall-clock budget on the injected [`Clock`], in nanoseconds from the
    /// phase's first tick. Once elapsed, nothing further is issued and the
    /// phase drains what it already placed.
    pub duration_ns: Option<i64>,
    /// Maximum credits in flight at once across every worker group. `None` is
    /// unbounded, bounded in practice only by the transport's own lane.
    pub concurrency: Option<usize>,
    /// Maximum credits awaiting their first token at once across every worker
    /// group — the run-wide twin of the local path's prefill slot pool. A credit
    /// leaves the pool on its `FirstToken` report or, failing that, on its
    /// terminal return, mirroring `request_rate`'s own
    /// first-token-or-terminal release.
    pub prefill_concurrency: Option<usize>,
    /// Mean arrival rate in requests per second. `None` issues as fast as the
    /// concurrency cap allows.
    pub rate_per_sec: Option<f64>,
    /// The arrival *process* [`Self::rate_per_sec`] is the mean of.
    pub arrival: ArrivalShape,
    /// Ramp [`Self::concurrency`] from `1` to its authored value over the
    /// ramp's duration, instead of holding it flat for the whole phase.
    pub concurrency_ramp: Option<IssuerRamp>,
    /// The same for [`Self::prefill_concurrency`].
    pub prefill_ramp: Option<IssuerRamp>,
    /// Ramp [`Self::rate_per_sec`] from a duration-derived floor up to its
    /// authored value. Only meaningful on a rate-paced phase.
    pub rate_ramp: Option<IssuerRamp>,
    /// Drive [`Self::rate_per_sec`] along a piecewise-linear schedule, starting
    /// after [`Self::rate_ramp`] (if any) has run its course. Only meaningful
    /// on a rate-paced phase.
    pub rate_series: Option<RateSeriesSchedule>,
    /// Close a `ramp_until_fail` SLA loop over this phase's own admission.
    ///
    /// The lowered form of the authored `adaptive_scale`, exactly as the local
    /// scheduled path lowers it (`crate::runtime`'s `adaptive_run_config`), so
    /// the controller drives an **unmodified** `aiperf_workloads::adaptive`
    /// controller: only the actuator it turns and the sampler it reads are
    /// controller-shaped. See `PhaseActuators`.
    pub adaptive: Option<AdaptiveRunConfig>,
    /// Simulate a closed-loop user population instead of drawing arrivals from a
    /// rate process.
    ///
    /// Mutually exclusive with [`Self::rate_per_sec`] by construction: admission
    /// leaves the rate `None` for such a phase, which selects `PhasePacer`'s
    /// unpaced arm and hands arrival timing entirely to the
    /// [`UserCentricCursor`] installed for the phase. The population's own
    /// aggregate rate lives in the shape, because `users` and `rate` jointly
    /// define the per-user cadence rather than an inter-arrival distribution.
    ///
    /// [`UserCentricCursor`]: super::user_centric_cursor::UserCentricCursor
    pub user_centric: Option<UserCentricShape>,
    /// A `fixed_schedule` phase's replay schedule. When present, the phase
    /// draws from a [`FixedScheduleCursor`] anchored at its own start, which
    /// owns every turn's arrival time.
    ///
    /// [`FixedScheduleCursor`]: super::fixed_schedule_cursor::FixedScheduleCursor
    pub fixed_schedule:
        Option<std::sync::Arc<crate::kernel::distributed_hooks::FixedSchedulePhaseFacts>>,
    /// The graph engine's AgentPerf v2 loop this phase drives. When present,
    /// the phase draws from a
    /// [`GraphLoopCursor`](super::graph_loop_cursor::GraphLoopCursor) and ends
    /// when every lane passed its slice.
    pub graph_loop: Option<crate::kernel::distributed_hooks::DistributedGraphLoopFacts>,
}

impl IssuerPhase {
    /// Retain the existing warmup, graph-payload and assessment barriers.
    #[must_use]
    fn drain_requirement(&self) -> DrainRequirement {
        if self.graph_mode.is_some() || self.graph_loop.is_some() {
            DrainRequirement::Payload
        } else if self.is_warmup || self.adaptive.is_some() {
            DrainRequirement::Barrier
        } else {
            DrainRequirement::None
        }
    }
}

/// The graph loop the current phase drives.
struct ActiveGraphLoop {
    phase: u32,
    lanes: Rc<RefCell<super::super::graph_loop_cursor::GraphLoopLanes>>,
    /// A primer-only WARMUP phase: its cursor exhausts on its own and its phase
    /// ends when the primers drain, so it never takes the loop finish.
    is_warmup: bool,
    finish_sent: bool,
}

/// The arrival process one controller-owned phase reproduces.
///
/// The controller's issuer is the one place in a distributed run where the
/// authored arrival process is even expressible: it is the run's single issuer,
/// so one seeded stream here produces one coherent aggregate arrival process.
/// Each worker group drawing its own independent stream would not — N
/// independent Poisson processes at rate `r/N` superpose to a Poisson process
/// at rate `r` only in distribution, never in a reproducible sample path.
///
/// [`Self::rng_root`] is therefore derived once, at admission, from the run's
/// effective seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArrivalShape {
    /// Inter-arrival distribution. [`ArrivalPattern::Constant`] keeps the fixed
    /// base grid; [`ArrivalPattern::Poisson`] and [`ArrivalPattern::Gamma`] draw
    /// one interval per credit from the seeded generator.
    pub pattern: ArrivalPattern,
    /// Gamma shape parameter. `None` means `1.0`, which is exactly Poisson.
    pub smoothness: Option<f64>,
    /// Root the interval generator derives its oracle-labelled stream from
    /// (`timing.request.{poisson,gamma}_interval`), so two runs of the same
    /// authored run draw the same inter-arrival sequence in every phase.
    pub rng_root: RngRoot,
}

impl Default for ArrivalShape {
    /// The fixed grid, which is what a phase with no authored jitter wants and
    /// what every pre-existing caller expressed by carrying only a rate.
    fn default() -> Self {
        Self {
            pattern: ArrivalPattern::Constant,
            smoothness: None,
            rng_root: RngRoot::new(Some(0)),
        }
    }
}

/// One phase's arrival schedule, addressed by the index of the credit it paces.
///
/// Addressed by index rather than advanced by call because [`run_phase`] can ask
/// for the same slot's fire time more than once: a credit that draws
/// [`CreditRouterError::NoDispatchableWorkerGroup`] is returned to the cursor
/// without consuming its slot, and a jittered pacer that drew a fresh interval
/// on the retry would skew the whole remaining schedule, so the cursor is
/// forward-only and never rewinds.
///
/// [`run_phase`]: ControllerCreditIssuer::run_phase
enum PhasePacer {
    /// No authored rate: issue as fast as the concurrency cap allows.
    Unpaced,
    /// The fixed base grid, `phase_start + index * interval_ns`.
    ///
    /// The period is `(1e9 / rate).round()` nanoseconds, rounded once. Preserved
    /// bit-for-bit rather than routed through [`aiperf_workloads::adaptive::intervals::Constant`],
    /// whose `secs_to_ns(1.0 / rate)` is a different floating-point expression of the
    /// same quantity and need not round identically.
    ///
    /// This grid keeps the once-rounded period, so for a rate whose `1/rate` is
    /// not a whole number of nanoseconds it drifts from the oracle's float
    /// `target += 1/rate` by a fraction of a nanosecond per fire, while
    /// `Constant` (and therefore the renewal arm) carries that remainder and
    /// stays on the exact grid. The two arms therefore agree bit-for-bit only
    /// for whole-nanosecond periods; the retained drift here is documented, not
    /// an oversight.
    Fixed {
        /// Nanoseconds between successive fires.
        interval_ns: i64,
    },
    /// A seeded renewal process: each new slot adds one interval to the last
    /// resolved target offset. The first arrival is one drawn interval after
    /// phase start, as in `RequestRateWorkload::execute`. Rate revisions may
    /// consume replacement draws and advance the pending slot's target without
    /// advancing its index; subsequent slots continue from that resolved offset.
    ///
    /// The generator is shared rather than owned because a phase carrying a
    /// `rate_ramp` or a `rate_series` retargets it from a spawned actuator task
    /// through [`IntervalGenerator::set_rate`], exactly as the local scheduled
    /// path retargets the one generator its workload paces against. Each draw or
    /// rate update releases its generator borrow before any await.
    Renewal {
        /// The seeded inter-arrival generator.
        intervals: Rc<RefCell<Box<dyn IntervalGenerator>>>,
        /// Slots drawn so far; also the next undrawn slot index. Replacement
        /// draws caused by rate revisions do not increment this counter.
        drawn: u64,
        /// Resolved pending target offset from phase start, in nanoseconds.
        cumulative_ns: i64,
    },
}

impl PhasePacer {
    /// Build the pacer one phase's authored arrival process asks for.
    fn for_phase(phase: &IssuerPhase) -> Result<Self, CreditIssuerError> {
        let Some(rate) = phase.rate_per_sec else {
            return Ok(Self::Unpaced);
        };
        if !rate.is_finite() || rate <= 0.0 {
            return Err(CreditIssuerError::Actuator(format!(
                "request rate must be positive and finite, got {rate}"
            )));
        }
        // A closed-form grid cannot express a rate that changes during the
        // phase: `phase_start + index * interval_ns` has one interval for the
        // whole phase by construction. So a `constant` phase carrying a rate
        // actuator takes the cumulative arm over `aiperf_workloads::adaptive`'s own
        // `Constant` generator -- which is exactly what the local scheduled
        // path paces such a phase against. A `constant` phase with NO rate
        // actuator keeps the bit-for-bit grid, unchanged.
        let rate_is_actuated = phase.rate_ramp.is_some()
            || phase.rate_series.is_some()
            || matches!(
                phase
                    .adaptive
                    .as_ref()
                    .map(|config| config.control_variable),
                Some(AdaptiveControlVariable::RequestRate)
            );
        let pattern = phase.arrival.pattern;
        // A burst pattern has no rate to pace against by construction, and a
        // constant one keeps the once-rounded fixed grid.
        let is_fixed_grid = matches!(
            pattern,
            ArrivalPattern::Constant | ArrivalPattern::ConcurrencyBurst
        ) && !rate_is_actuated;
        if is_fixed_grid {
            return Ok(Self::Fixed {
                interval_ns: (1e9 / rate).round() as i64,
            });
        }
        Ok(Self::Renewal {
            intervals: Rc::new(RefCell::new(
                make_interval_generator(
                    pattern,
                    Some(rate),
                    phase.arrival.smoothness,
                    phase.arrival.rng_root,
                )
                .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?,
            )),
            drawn: 0,
            cumulative_ns: 0,
        })
    }

    /// The generator a rate actuator retargets, or `None` for a pacer that has
    /// none (unpaced, or the fixed grid).
    fn intervals(&self) -> Option<Rc<RefCell<Box<dyn IntervalGenerator>>>> {
        match self {
            Self::Unpaced | Self::Fixed { .. } => None,
            Self::Renewal { intervals, .. } => Some(intervals.clone()),
        }
    }

    /// Draw the following ordinary arrival before attempting this tick's admission.
    fn draw_interval_ns(&mut self) -> Option<i64> {
        match self {
            Self::Unpaced => None,
            Self::Fixed { interval_ns } => Some(*interval_ns),
            Self::Renewal { intervals, .. } => Some(intervals.borrow_mut().next_interval_ns()),
        }
    }

    /// Absolute fire time for the credit at `index`, or `None` when unpaced.
    ///
    /// Idempotent for a given `index`, and never rewinds: successive calls ask
    /// for the same index or a later one.
    fn fire_ns(&mut self, phase_start_ns: i64, index: u64) -> Option<i64> {
        match self {
            Self::Unpaced => None,
            Self::Fixed { interval_ns } => {
                Some(phase_start_ns.saturating_add((index as i64).saturating_mul(*interval_ns)))
            }
            Self::Renewal {
                intervals,
                drawn,
                cumulative_ns,
            } => {
                debug_assert!(
                    *drawn == 0 || index + 1 >= *drawn,
                    "PhasePacer::fire_ns asked for slot {index} after already drawing past slot \
                     {}; a caller must only retry the last-drawn index or advance, never rewind, \
                     or every later arrival in this phase silently skews",
                    drawn.saturating_sub(1)
                );
                while *drawn <= index {
                    let interval_ns = intervals.borrow_mut().next_interval_ns();
                    *cumulative_ns = cumulative_ns.saturating_add(interval_ns);
                    *drawn += 1;
                }
                Some(phase_start_ns.saturating_add(*cumulative_ns))
            }
        }
    }
}

/// What one adaptive decision retargets on the controller's own admission.
///
/// Both arms are the *same* shared handles the ramp drivers already write and
/// the issue loop already re-reads on every pass, which is the whole reason an
/// adaptive controller is expressible here at all: applying a decision needs no
/// new read path, no new wake-up, and no new agreement with the issue loop.
enum AdaptiveTarget {
    /// An integer admission cap ([`PhaseActuators::concurrency`] or
    /// [`PhaseActuators::prefill_concurrency`]).
    Cap(Rc<Cell<Option<usize>>>),
    /// A requested graph-node target, emitted as acknowledged partitioned directives.
    NodeCap(Rc<Cell<Option<usize>>>),
    /// The arrival process's mean rate, through the pacer's own generator.
    Rate(Rc<RefCell<Box<dyn IntervalGenerator>>>),
    /// The simulated user population of a `user_centric` phase, through the
    /// cursor's own pool.
    ///
    /// Unlike the other two this is not a single number the issue loop re-reads:
    /// raising it schedules staggered spawn slots and lowering it withholds
    /// replacements, so the decision is applied by the same pool the cursor
    /// draws from and takes effect at the population's own cadence.
    Users(Rc<ControllerUserPool>),
}

/// Applies one phase's adaptive decisions to the controller's live admission.
///
/// The controller-owned twin of `aiperf_workloads::adaptive`'s `SlotPoolActuator` and
/// `RequestRateActuator`. It is a separate implementation rather than a reuse of
/// those because a controller-owned phase has no `SlotPool`: admission is one
/// integer the single issue loop compares its in-flight ledger against, not a
/// pool of per-request permits. The clamp, truncation, and
/// generator-took-the-rate checks are deliberately identical, so the same
/// authored bounds produce the same applied values on both paths.
struct IssuerAdaptiveActuator {
    variable: &'static str,
    target: AdaptiveTarget,
    minimum: f64,
    maximum: f64,
    /// [`PhaseActuators::admission_raised`], fired on a raise for exactly the
    /// reason a slot ramp fires it: an issue loop parked at the cap would
    /// otherwise not act on the new value until the next terminal return.
    raised: Rc<tokio::sync::Notify>,
}

impl ControlActuator for IssuerAdaptiveActuator {
    fn variable(&self) -> &'static str {
        self.variable
    }

    fn minimum(&self) -> f64 {
        self.minimum
    }

    fn maximum(&self) -> f64 {
        self.maximum
    }

    fn current(&self) -> f64 {
        match &self.target {
            // An unset cap cannot occur: admission refuses an adaptive
            // concurrency phase with no cap to control, and the controller's
            // own `start` writes its minimum before the first assessment. The
            // minimum is the safe reading if it somehow did.
            AdaptiveTarget::Cap(cap) | AdaptiveTarget::NodeCap(cap) => {
                cap.get().map_or(self.minimum, |value| value as f64)
            }
            AdaptiveTarget::Rate(intervals) => intervals.borrow().rate(),
            AdaptiveTarget::Users(pool) => pool.target_users() as f64,
        }
    }

    fn set(&self, value: f64) -> Result<f64, AdaptiveError> {
        if !value.is_finite() {
            return Err(AdaptiveError::Actuator(format!(
                "adaptive {} control value must be finite, got {value}",
                self.variable
            )));
        }
        let value = value.clamp(self.minimum, self.maximum);
        match &self.target {
            AdaptiveTarget::Cap(cap) | AdaptiveTarget::NodeCap(cap) => {
                // `trunc`, matching `SlotPoolActuator::set`: a decision of 7.9
                // admits 7, never 8, so the controller never overshoots an
                // authored maximum by rounding.
                let next = value.trunc() as usize;
                let previous = cap.replace(Some(next));
                if previous.is_none_or(|previous| next > previous)
                    || (matches!(self.target, AdaptiveTarget::NodeCap(_)) && previous != Some(next))
                {
                    self.raised.notify_one();
                }
                Ok(next as f64)
            }
            AdaptiveTarget::Rate(intervals) => {
                intervals
                    .borrow_mut()
                    .set_rate(value)
                    .map_err(|error| AdaptiveError::Actuator(error.to_string()))?;
                let actual = intervals.borrow().rate();
                if !actual.is_finite()
                    || (actual - value).abs() > f64::EPSILON * value.abs().max(1.0)
                {
                    return Err(AdaptiveError::Actuator(
                        "this phase's arrival generator does not support request-rate control"
                            .to_owned(),
                    ));
                }
                // A rate raise admits nothing on its own — the pacer's next
                // draw is what fires — so no wake-up is needed or wanted here.
                Ok(actual)
            }
            AdaptiveTarget::Users(pool) => {
                // `trunc`, for the same reason as a cap: a decision of 7.9 runs
                // 7 users, never 8, so the population never overshoots the
                // authored maximum by rounding.
                let next = value.trunc().max(1.0) as usize;
                let previous = pool.target_users();
                pool.retarget(next).map_err(AdaptiveError::Actuator)?;
                if next > previous {
                    // A scale-up pushes spawn slots that are due immediately, so
                    // an issue loop parked against the population's cadence has
                    // to be woken to act on them.
                    self.raised.notify_one();
                }
                Ok(next as f64)
            }
        }
    }

    fn snapshot(&self) -> ControlSnapshot {
        // A user population is the one control variable whose target and actual
        // genuinely differ: a scale-down is applied instantly but drains over
        // the users' own remaining turns, and reporting the target as the actual
        // would hide exactly that lag from the adaptive summary.
        if let AdaptiveTarget::Users(pool) = &self.target {
            let (target, active, retiring) = pool.snapshot();
            return ControlSnapshot {
                target_value: target as f64,
                actual_value: active as f64,
                active_users: Some(active),
                retiring_users: Some(retiring),
                // The controller retires a user by withholding its replacement,
                // never by cancelling a turn already on the wire.
                cancelled: Some(0),
            };
        }
        ControlSnapshot {
            target_value: self.current(),
            actual_value: self.current(),
            active_users: None,
            retiring_users: None,
            cancelled: None,
        }
    }
}

/// Upper bound on [`WindowInbox::completed`]'s total accumulated length
/// across every report folded into one assessment window.
///
/// Each individual [`AdaptiveWindowReport`](super::protocol::AdaptiveWindowReport)
/// is already capped at decode
/// ([`MAX_ADAPTIVE_WINDOW_SAMPLES`](super::protocol::MAX_ADAPTIVE_WINDOW_SAMPLES)),
/// but `AdaptiveWindow` is unsolicited -- nothing bounds how many reports a
/// group (or a corrupted/hostile sender) sends between two `take()` calls.
/// The in-flight credit cap that mitigates other unsolicited-frame paths does
/// not apply here: reporting a window costs no credit. A generous multiple of
/// the per-report cap tolerates a large worker-group fleet each reporting
/// once per window. Exceeding it fails the run with a named resource-bound
/// diagnostic before folding any part of the report: a successful assessment
/// must never silently exclude valid samples.
const MAX_ADAPTIVE_WINDOW_INBOX_SAMPLES: usize = super::protocol::MAX_ADAPTIVE_WINDOW_SAMPLES * 64;

/// Every worker group's reported samples for the assessment window currently
/// open at the controller.
#[derive(Default)]
struct WindowInbox {
    completed: Vec<RequestSample>,
    errors: usize,
    cancelled: usize,
}

/// The [`WindowSampler`] a controller-owned adaptive phase assesses from.
///
/// # Why the merged window takes the controller's boundary, not the reports'
///
/// Each [`AdaptiveWindowReport`](super::protocol::AdaptiveWindowReport)
/// carries the producing worker group's own `start_ns`/`end_ns`, on that
/// process's clock. Those instants are not comparable across groups and are not
/// comparable to the controller's clock either, so a union of them would be an
/// arithmetic of unrelated timelines — and `elapsed_sec` is not a cosmetic
/// field: it is the denominator of `WindowStats::throughput`, which an SLA
/// filter on `request_throughput` or `output_token_throughput` reads directly.
/// The controller's assessment period *is* the interval over which it is asking
/// "how much work completed", so the period's own boundary is the honest
/// denominator, and it is exactly what the local path uses (its sampler's
/// `take(now_ns)` spans the previous take to now on the one run clock).
///
/// The sums are unaffected by the choice: samples concatenate and counts add,
/// exactly, whatever boundary is stamped on the result.
///
/// Phase index, inbox, and lifetime sample counter of the currently-running
/// adaptive controller, as stored on [`ControllerCreditIssuer::adaptive_windows`].
type AdaptiveWindowRoute = (u32, Rc<RefCell<WindowInbox>>, Rc<Cell<u64>>);

struct ControllerWindowSampler {
    inbox: Rc<RefCell<WindowInbox>>,
    window_started_at_ns: i64,
    /// Raised when the controller's own assessment asks for the sustain cutoff.
    ///
    /// The cutoff itself cannot be applied here — see
    /// [`ControllerCreditCommand::AdaptiveSustain`](super::protocol::ControllerCreditCommand::AdaptiveSustain)
    /// — so this records the request and [`ControllerCreditIssuer::run_phase`]
    /// broadcasts it to the groups that can.
    sustain_requested: Rc<Cell<bool>>,
    /// [`PhaseActuators::admission_raised`], fired alongside the request above.
    ///
    /// The assessment runs on its own task, and the issue loop is typically
    /// parked against admission when a decision lands. Without this wake-up the
    /// cutoff would sit in the cell until some *other* event happened to move
    /// the loop, which on a phase whose credits are all in flight can be the
    /// rest of the phase.
    wake: Rc<tokio::sync::Notify>,
}

impl WindowSampler for ControllerWindowSampler {
    // The controller observes no request lifecycle: it holds credit identities,
    // not tokens or usage. Every per-request hook is therefore unreachable by
    // construction, and implemented as a no-op rather than a panic so a future
    // caller that wires an observer here degrades to "no samples" instead of
    // killing the run's one issue loop.
    fn on_record(&mut self, _record: &aiperf_core::model::metrics::RecordIngest) {}
    fn on_sample(
        &mut self,
        _request_started_ns: i64,
        _status: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
        _sample: Option<aiperf_workloads::adaptive::RequestSample>,
    ) {
    }
    fn on_arrival(&mut self, _uuid: uuid::Uuid, _at_ns: i64) {}
    fn on_token(&mut self, _uuid: uuid::Uuid, _at_ns: i64) {}
    fn on_terminal(
        &mut self,
        _uuid: uuid::Uuid,
        _status: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
        _at_ns: i64,
    ) {
    }

    fn ignore_records_started_before(&mut self, _at_ns: i64) {
        self.sustain_requested.set(true);
        self.wake.notify_one();
    }

    fn take(&mut self, end_ns: i64) -> WindowStats {
        let start_ns = self.window_started_at_ns;
        self.window_started_at_ns = end_ns;
        let mut inbox = self.inbox.borrow_mut();
        WindowStats {
            successful_requests: std::mem::take(&mut inbox.completed),
            errors: std::mem::take(&mut inbox.errors),
            cancelled: std::mem::take(&mut inbox.cancelled),
            elapsed_sec: end_ns.saturating_sub(start_ns).max(0) as f64 / 1e9,
            start_ns,
            end_ns,
        }
    }
}

/// One phase's adaptive controller, its inbox, and the task assessing it.
struct PhaseAdaptive {
    scale: Rc<AdaptiveScale>,
    inbox: Rc<RefCell<WindowInbox>>,
    sustain_requested: Rc<Cell<bool>>,
    assessment: tokio::task::JoinHandle<()>,
    /// Total samples folded into this phase's controller across its whole
    /// lifetime, never reset by a window `take()`. `finalize_adaptive` warns
    /// when this is still zero: a phase whose worker groups never shipped a
    /// window (e.g. the wire report was dropped, or every group missed the
    /// phase) still exits success today, with the control variable pinned at
    /// its authored minimum and no diagnostic -- see this codebase's own
    /// mutation check for exactly that degraded mode.
    folded_samples: Rc<Cell<u64>>,
}

/// One phase's live, time-varying admission state, plus the tasks driving it.
///
/// # Why this exists rather than a tick arm in the issue loop
///
/// The local scheduled path drives ramps from independent clock-driven tasks
/// ([`RampDriver::spawn_local`], [`RateSeriesDriver::spawn_local`]) that mutate
/// shared actuator handles the workload re-reads on every pass; nothing polls
/// them from inside the workload's own `select!`. The controller's issuer runs
/// inside the same kind of [`tokio::task::LocalSet`]
/// ([`crate::distributed::controller::run_distributed`] drives it under `local.block_on`),
/// so the identical mechanism applies here with no new machinery: this type is
/// the shared state, and [`Self::start`] spawns the same drivers over it.
///
/// # Lifetime
///
/// The whole thing is a local of
/// [`run_phase`](ControllerCreditIssuer::run_phase), so every exit path from
/// that method — including `?` propagation — drops it, and [`Drop`] aborts
/// every spawned task. A tokio [`JoinHandle`](tokio::task::JoinHandle) does not
/// abort on its own drop, so without this a phase-`N` ramp would keep running
/// after phase `N` ended. It could not corrupt phase `N + 1` (which builds
/// fresh state), but it would leak a task per phase for the whole run.
struct PhaseActuators {
    /// Current in-flight cap. Read by the issue loop on every pass and written
    /// by a `concurrency_ramp` driver; equal to the authored value for the
    /// whole phase when no ramp is authored.
    concurrency: Rc<Cell<Option<usize>>>,
    /// The same for the prefill gate.
    prefill_concurrency: Rc<Cell<Option<usize>>>,
    /// Fired whenever a slot ramp *raises* one of the caps above.
    ///
    /// Without it, an issue loop parked at the cap would only wake on an
    /// inbound event, so a rising ramp could not take effect until the next
    /// terminal return — turning a `1 -> N` concurrency ramp into "one extra
    /// credit per completion", which is not the authored trajectory. This is
    /// the controller's equivalent of `SlotPool::set_limit` waking its waiters.
    ///
    /// [`tokio::sync::Notify::notify_one`] stores a permit when nobody is
    /// waiting, so a raise landing between the loop's cap read and its
    /// `notified()` still wakes it; a stale permit only costs one extra
    /// re-check of a cap that has not moved.
    admission_raised: Rc<tokio::sync::Notify>,
    /// Whether [`Self::admission_raised`] has any producer at all.
    has_slot_ramp: bool,
    ramps: Vec<RampHandle>,
    rate_series: Option<
        tokio::task::JoinHandle<Result<(), aiperf_workloads::adaptive::intervals::IntervalError>>,
    >,
    /// This phase's adaptive controller, when one is authored.
    adaptive: Option<PhaseAdaptive>,
}

impl PhaseActuators {
    /// Build this phase's actuator state and spawn one driver per authored
    /// actuator, in the same order the local scheduled path's `ramp_controller`
    /// constructs them.
    ///
    /// `intervals` is the pacer's generator, present only when the phase paces
    /// against a renewal process; a rate actuator without one is refused rather
    /// than silently dropped.
    ///
    /// Ramps and zero-delay series apply their start values synchronously,
    /// before the caller's first issue trial. A series following a rate ramp
    /// waits the ramp's authored duration before applying its initial value.
    fn start(
        phase: &IssuerPhase,
        clock: &Rc<dyn Clock>,
        utc_anchor: Option<UtcMonotonicAnchor>,
        intervals: Option<Rc<RefCell<Box<dyn IntervalGenerator>>>>,
        user_pool: Option<Rc<ControllerUserPool>>,
        adaptive_live: Option<&crate::phase::execute::adaptive_live::AdaptiveLivePublisher>,
    ) -> Result<Self, CreditIssuerError> {
        let concurrency = Rc::new(Cell::new(phase.concurrency));
        let prefill_concurrency = Rc::new(Cell::new(phase.prefill_concurrency));
        let admission_raised = Rc::new(tokio::sync::Notify::new());
        // Kept out of the actuator construction below, which consumes the
        // original when it builds the rate series.
        let intervals_for_adaptive = intervals.clone();
        let mut ramps = Vec::new();

        if let Some(ramp) = &phase.concurrency_ramp {
            let target = phase.concurrency.ok_or_else(|| {
                CreditIssuerError::Actuator(
                    "concurrency_ramp requires a concurrency cap".to_owned(),
                )
            })?;
            ramps.push(spawn_slot_ramp(
                clock,
                ramp,
                target,
                concurrency.clone(),
                admission_raised.clone(),
            )?);
        }
        if let Some(ramp) = &phase.prefill_ramp {
            let target = phase.prefill_concurrency.ok_or_else(|| {
                CreditIssuerError::Actuator(
                    "prefill_ramp requires a prefill_concurrency cap".to_owned(),
                )
            })?;
            ramps.push(spawn_slot_ramp(
                clock,
                ramp,
                target,
                prefill_concurrency.clone(),
                admission_raised.clone(),
            )?);
        }
        if let Some(ramp) = &phase.rate_ramp {
            let intervals = intervals.clone().ok_or_else(|| {
                CreditIssuerError::Actuator(
                    "rate_ramp requires a rate-paced phase whose arrival intervals can be \
                     retargeted"
                        .to_owned(),
                )
            })?;
            let target = phase.rate_per_sec.ok_or_else(|| {
                CreditIssuerError::Actuator("rate_ramp requires an authored rate".to_owned())
            })?;
            // The same floor the local scheduled path starts a rate ramp from:
            // one update interval's worth of the target rate, so the first
            // sampled value is a real arrival rate rather than zero.
            let duration_ns = ramp_duration_ns(ramp)?;
            // The oracle's public `AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL`
            // override moves both the start formula and the cadence; an
            // invalid value fails issuance naming the variable.
            let update_interval_ns =
                aiperf_workloads::timing::rate_ramp_update_interval_override_ns()
                    .map_err(|error| CreditIssuerError::Actuator(format!("rate_ramp: {error}")))?
                    .unwrap_or(RATE_RAMP_UPDATE_INTERVAL_NS);
            let start = target * update_interval_ns as f64 / duration_ns as f64;
            let config = RamperConfig::from_seconds(start, target, ramp.duration_seconds)
                .and_then(|config| config.with_update_interval_ns(update_interval_ns))
                .map_err(|error| CreditIssuerError::Actuator(format!("rate_ramp: {error}")))?;
            let strategy = ramp_strategy(ramp.curve, config, ramp.rng_root)
                .map_err(|error| CreditIssuerError::Actuator(format!("rate_ramp: {error}")))?;
            ramps.push(
                RampDriver::new_checked(clock.clone(), strategy, move |value| {
                    intervals.borrow_mut().set_rate(value)?;
                    Ok(())
                })
                .spawn_local()
                .map_err(|error| CreditIssuerError::Actuator(format!("rate_ramp: {error}")))?,
            );
        }

        // Started after the ramps, matching the local path's controller ordering.
        // With a positive delay, the series applies its initial rate at handoff,
        // before its first cadence sleep; the ramp's final target write can still
        // follow that application. A zero-delay series applies synchronously.
        let rate_series = match &phase.rate_series {
            None => None,
            Some(schedule) => {
                let intervals = intervals.ok_or_else(|| {
                    CreditIssuerError::Actuator(
                        "rate_series requires a rate-paced phase whose arrival intervals can be \
                         retargeted"
                            .to_owned(),
                    )
                })?;
                let start_delay_ns = match &phase.rate_ramp {
                    Some(ramp) => ramp_duration_ns(ramp)?,
                    None => 0,
                };
                Some(
                    RateSeriesDriver::new(
                        clock.clone(),
                        schedule.clone(),
                        intervals,
                        start_delay_ns,
                    )
                    .spawn_local()
                    .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?,
                )
            }
        };

        // Last, and deliberately after every ramp has applied its start value:
        // the adaptive controller's own `start` writes the authored minimum
        // onto the same cell a `concurrency_ramp` would write, and admission
        // refuses that combination, so the ordering is about the *rate*
        // actuators — an adaptive request_rate phase must see the pacer's
        // generator in its post-start state before it begins retargeting it.
        let adaptive = match &phase.adaptive {
            None => None,
            Some(_) => Some(Self::start_adaptive(
                phase,
                clock,
                utc_anchor,
                &concurrency,
                &prefill_concurrency,
                &intervals_for_adaptive,
                &admission_raised,
                &user_pool,
            )?),
        };
        // Synchronously before the first await, so the assessment loop spawned
        // above cannot judge a window before the sink is attached.
        if let (Some(adaptive), Some(live), Some(config)) =
            (&adaptive, adaptive_live, &phase.adaptive)
        {
            adaptive.scale.set_live_windows(live.windows(config));
        }
        let adaptive_moves_a_cap = adaptive.is_some()
            && matches!(
                phase
                    .adaptive
                    .as_ref()
                    .map(|config| config.control_variable),
                Some(AdaptiveControlVariable::Concurrency)
                    | Some(AdaptiveControlVariable::PrefillConcurrency)
            );

        Ok(Self {
            concurrency,
            prefill_concurrency,
            admission_raised,
            has_slot_ramp: phase.concurrency_ramp.is_some()
                || phase.prefill_ramp.is_some()
                || adaptive_moves_a_cap,
            ramps,
            rate_series,
            adaptive,
        })
    }

    /// Build this phase's adaptive controller over the admission handles above
    /// and start its clock-paced assessment loop.
    ///
    /// The controller, its step policy, its SLA evaluator, and its artifact
    /// schema are `aiperf_workloads::adaptive`'s, unmodified and built by that
    /// crate's own `build_adaptive_scale`. Only two things are
    /// controller-shaped: the actuator (which writes admission state instead of
    /// a `SlotPool`) and the sampler (which folds reported windows instead of
    /// observing local requests).
    #[allow(clippy::too_many_arguments)]
    fn start_adaptive(
        phase: &IssuerPhase,
        clock: &Rc<dyn Clock>,
        utc_anchor: Option<UtcMonotonicAnchor>,
        concurrency: &Rc<Cell<Option<usize>>>,
        prefill_concurrency: &Rc<Cell<Option<usize>>>,
        intervals: &Option<Rc<RefCell<Box<dyn IntervalGenerator>>>>,
        admission_raised: &Rc<tokio::sync::Notify>,
        user_pool: &Option<Rc<ControllerUserPool>>,
    ) -> Result<PhaseAdaptive, CreditIssuerError> {
        let config = phase
            .adaptive
            .as_ref()
            .ok_or_else(|| CreditIssuerError::Actuator("adaptive phase has no policy".into()))?;
        let target = match config.control_variable {
            AdaptiveControlVariable::Concurrency => AdaptiveTarget::Cap(concurrency.clone()),
            AdaptiveControlVariable::PrefillConcurrency => {
                if phase.graph_mode.is_some() {
                    AdaptiveTarget::NodeCap(prefill_concurrency.clone())
                } else {
                    AdaptiveTarget::Cap(prefill_concurrency.clone())
                }
            }
            AdaptiveControlVariable::RequestRate => {
                AdaptiveTarget::Rate(intervals.clone().ok_or_else(|| {
                    CreditIssuerError::Actuator(
                        "adaptive request_rate requires a rate-paced phase whose arrival \
                             intervals can be retargeted"
                            .to_owned(),
                    )
                })?)
            }
            // Admission already refuses this on any phase that is not
            // `user_centric`, so the pool is present whenever this arm is
            // reached; the error is the structural backstop for a caller
            // driving `run_phase` directly with a hand-built phase.
            AdaptiveControlVariable::Users => {
                AdaptiveTarget::Users(user_pool.clone().ok_or_else(|| {
                    CreditIssuerError::Actuator(
                        "adaptive `users` requires a user_centric phase, whose simulated \
                         population is the only thing such a controller can resize"
                            .to_owned(),
                    )
                })?)
            }
        };
        let actuator: Rc<dyn ControlActuator> = Rc::new(IssuerAdaptiveActuator {
            variable: control_variable_name(config.control_variable),
            target,
            minimum: config.minimum,
            maximum: config.maximum,
            raised: admission_raised.clone(),
        });
        let inbox = Rc::new(RefCell::new(WindowInbox::default()));
        let sustain_requested = Rc::new(Cell::new(false));
        let sampler: SharedWindowSampler =
            Rc::new(RefCell::new(Box::new(ControllerWindowSampler {
                inbox: inbox.clone(),
                window_started_at_ns: clock.now_ns(),
                sustain_requested: sustain_requested.clone(),
                wake: admission_raised.clone(),
            })));
        let mut config = config.clone();
        // This is the issuer's own run-scoped pairing, shared with its router,
        // not a worker's sidecar anchor or a fresh phase-start calibration.
        // Leave both absent on capture failure; the shared builder supplies
        // runtime-only coordinates and clears UTC for every virtual clock.
        config.correlation.runtime_origin_ns = utc_anchor.map(|anchor| anchor.monotonic_ns);
        config.correlation.wall_clock_origin_ns = utc_anchor.map(|anchor| anchor.utc_ns);
        let scale = build_adaptive_scale(config, clock.clone(), actuator, sampler)
            .map_err(|error| CreditIssuerError::Actuator(format!("adaptive_scale: {error:#}")))?;
        scale
            .start()
            .map_err(|error| CreditIssuerError::Actuator(format!("adaptive_scale: {error}")))?;
        let assessment = tokio::task::spawn_local(scale.clone().assessment_loop());
        Ok(PhaseAdaptive {
            scale,
            inbox,
            sustain_requested,
            assessment,
            folded_samples: Rc::new(Cell::new(0)),
        })
    }

    /// Join completed rate tasks and cancel still-running ones at the phase boundary.
    async fn finish_rate_actuators(&mut self) -> Result<(), CreditIssuerError> {
        if let Some(handle) = self.rate_series.take() {
            if !handle.is_finished() {
                handle.abort();
            }
            match handle.await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => return Err(CreditIssuerError::Actuator(error.to_string())),
                Err(error) if error.is_cancelled() => {}
                Err(error) => return Err(CreditIssuerError::Actuator(error.to_string())),
            }
        }
        for handle in self.ramps.drain(..) {
            if handle.is_running() {
                handle.stop();
            }
            match handle.wait().await {
                Ok(()) | Err(aiperf_workloads::timing::RampTaskError::Cancelled) => {}
                Err(error) => return Err(CreditIssuerError::Actuator(error.to_string())),
            }
        }
        Ok(())
    }

    /// Whether a spawned actuator can still raise one of this phase's admission
    /// caps.
    ///
    /// `false` means a caller parked at the cap can wait on inbound events
    /// alone, because nothing else will ever move it — which keeps every phase
    /// that authors no slot ramp on exactly the wait it had before.
    fn has_slot_ramp(&self) -> bool {
        self.has_slot_ramp
    }
}

impl Drop for PhaseActuators {
    fn drop(&mut self) {
        for handle in &self.ramps {
            handle.stop();
        }
        if let Some(handle) = &self.rate_series {
            handle.abort();
        }
        if let Some(adaptive) = &self.adaptive {
            // As with ramp teardown, abort the raw assessment JoinHandle: it
            // does not cancel on drop, and a phase-N assessment must not mutate
            // phase-(N + 1) state.
            adaptive.assessment.abort();
            adaptive.scale.deactivate();
        }
    }
}

/// The authored ramp duration in nanoseconds, converted exactly as
/// `crate::runtime`'s `time_units::seconds_to_u64_ns` converts it, so a
/// controller-owned run derives the same rate-ramp floor as the local path.
fn ramp_duration_ns(ramp: &IssuerRamp) -> Result<u64, CreditIssuerError> {
    let seconds = ramp.duration_seconds;
    if !(seconds.is_finite() && seconds > 0.0 && seconds * 1e9 < i64::MAX as f64) {
        return Err(CreditIssuerError::Actuator(format!(
            "ramp duration must be finite, positive, and representable in nanoseconds, got \
             {seconds}"
        )));
    }
    Ok((seconds * 1e9).round_ties_even() as u64)
}

/// Spawn a driver ramping an admission cap from `1` up to `target`, which is
/// the same `1 -> target` span the local scheduled path ramps a `SlotPool`
/// over.
fn spawn_slot_ramp(
    clock: &Rc<dyn Clock>,
    ramp: &IssuerRamp,
    target: usize,
    cap: Rc<Cell<Option<usize>>>,
    raised: Rc<tokio::sync::Notify>,
) -> Result<RampHandle, CreditIssuerError> {
    let config = RamperConfig::from_seconds(1.0, target as f64, ramp.duration_seconds)
        .map_err(|error| CreditIssuerError::Actuator(format!("concurrency ramp: {error}")))?;
    let strategy = ramp_strategy(ramp.curve, config, ramp.rng_root)
        .map_err(|error| CreditIssuerError::Actuator(format!("concurrency ramp: {error}")))?;
    RampDriver::new(clock.clone(), strategy, move |value| {
        let next = value.round() as usize;
        let previous = cap.replace(Some(next));
        // Only a raise can unblock a parked issue loop; a lowered cap leaves it
        // parked, which is exactly what the lower cap means.
        if previous.is_none_or(|previous| next > previous) {
            raised.notify_one();
        }
    })
    .spawn_local()
    .map_err(|error| CreditIssuerError::Actuator(format!("concurrency ramp: {error}")))
}

/// When the issuer retires a worker group that has stopped proving liveness.
#[derive(Clone, Copy, Debug)]
pub struct LivenessPolicy {
    /// Silence, in nanoseconds on the injected clock, after which a group is
    /// evicted and everything it held is failed.
    pub timeout_ns: u64,
    /// How often the issuer wakes to check, in nanoseconds. Smaller costs more
    /// wakeups; larger delays detection by up to one interval.
    pub sweep_interval_ns: i64,
}

/// Terminal returns counted by kind.
///
/// A fixed set of counters rather than a map: `CreditReturnKind` is a closed
/// enum owned by `aiperf-routing`, so every kind has a field and a caller
/// asserting on one cannot silently miss a bucket that was never inserted.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TerminalTally {
    /// Completed normally.
    pub normal: u64,
    /// Failed on the worker group.
    pub failed: u64,
    /// Cancelled by the controller.
    pub cancelled: u64,
    /// Reported terminal more than once by the worker group.
    pub duplicate: u64,
    /// Reclaimed because the worker group was retired or evicted.
    pub worker_loss: u64,
}

impl TerminalTally {
    /// Total terminals across every kind.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.normal + self.failed + self.cancelled + self.duplicate + self.worker_loss
    }

    fn record(&mut self, kind: CreditReturnKind) {
        let slot = match kind {
            CreditReturnKind::Normal => &mut self.normal,
            CreditReturnKind::Failed => &mut self.failed,
            CreditReturnKind::Cancelled => &mut self.cancelled,
            CreditReturnKind::Duplicate => &mut self.duplicate,
            CreditReturnKind::WorkerLoss => &mut self.worker_loss,
        };
        *slot += 1;
    }
}

/// What a completed issue loop did.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct IssuerOutcome {
    /// Credits dispatched to a worker group.
    pub issued: u64,
    /// Terminal returns by kind. Every dispatched credit lands in exactly one
    /// bucket by the time the loop returns.
    pub terminals: TerminalTally,
    /// Credits placed on each worker group, by group id.
    pub placements: BTreeMap<u32, u64>,
    /// Root conversations the controller retired after a worker reported the
    /// endpoint-exact output-cap truncation signal.
    pub sessions_ended_on_truncation: u64,
    /// Authored turns never issued because of those retirements.
    pub turns_skipped_on_truncation: u64,
    /// Worker groups whose silence eviction lost in-flight credits or sticky
    /// sessions, or that had placed credits earlier in the run. Removing idle
    /// membership alone is non-terminal, but a group with lifetime placements
    /// still owes the run its completed measurements: the controller cannot
    /// idle-excuse it, so it is reported here, where the consumer records the
    /// liveness eviction and releases the drain barriers.
    pub evicted_worker_groups: Vec<u32>,
    /// Idle members removed without losing credits or sticky sessions, and
    /// without ever placing a credit. Kept separately so the controller can
    /// excuse unused members without failing the run or discarding any
    /// member's previously completed measurements; a member with lifetime
    /// placements goes to [`Self::evicted_worker_groups`] instead, because
    /// the controller cannot idle-excuse a group that still owes real
    /// artifacts.
    pub idle_evicted_worker_groups: Vec<u32>,
}

impl IssuerOutcome {
    /// Total terminal returns across every kind.
    #[must_use]
    pub fn settled(&self) -> u64 {
        self.terminals.total()
    }

    fn record_terminal(&mut self, kind: CreditReturnKind) {
        self.terminals.record(kind);
    }
}

/// Proof that the consumed ordinary issuer can produce no more work.
///
/// Only [`ControllerCreditIssuer::finish_issuing`] can mint this proof, after a
/// normally completed run and successful final ownership closure. It is not a
/// worker-exit, artifact-completeness, or remote lease-fence attestation.
/// Graph, agentic, and leased ownership are not currently certified.
///
/// The proof cannot be constructed, defaulted, or deserialized by consumers.
///
/// ```compile_fail,E0451
/// use aiperf_engine::distributed::credit::issuer::IssuerNoMoreWorkCertificate;
/// let proof = IssuerNoMoreWorkCertificate { _closed: () };
/// ```
///
/// ```compile_fail,E0599
/// use aiperf_engine::distributed::credit::issuer::IssuerNoMoreWorkCertificate;
/// let proof = IssuerNoMoreWorkCertificate::default();
/// ```
///
/// ```compile_fail,E0277
/// use aiperf_engine::distributed::credit::issuer::IssuerNoMoreWorkCertificate;
/// let proof: IssuerNoMoreWorkCertificate = serde_json::from_str("{}").unwrap();
/// ```
#[derive(Clone, Debug)]
pub struct IssuerNoMoreWorkCertificate {
    _closed: (),
}

/// The controller's one issuer: pacing, cursor, and the run's credit
/// dispatcher.
pub struct ControllerCreditIssuer<S: CreditCommandSink, C: ConversationCursor> {
    dispatcher: ControllerCreditDispatcher<S>,
    cursor: C,
    clock: Rc<dyn Clock>,
    /// This issuer's once-captured UTC pairing, shared with its credit router.
    /// No worker clock or per-phase capture can substitute for this timeline.
    utc_anchor: Option<UtcMonotonicAnchor>,
    /// Credits dispatched and not yet terminated, and the work each names. The
    /// planned credit is kept because a terminal return carries only a
    /// [`CreditId`], and the cursor needs the conversation it belonged to in
    /// order to release the next turn.
    in_flight: BTreeMap<CreditId, PlannedCredit>,
    /// Issuance has ended for these credits, but their terminal ownership is
    /// still live. They must never release work into the successor's cursor.
    retired_credit_phases: BTreeMap<CreditId, u32>,
    retired_cursors: BTreeMap<u32, Box<dyn ConversationCursor>>,
    /// Credits dispatched and not yet observed producing a first token, which is
    /// what a phase's `prefill_concurrency` bounds, mapped to the worker group
    /// id each was placed on. A credit leaves on its `FirstToken` report or on
    /// its terminal return, whichever arrives first — the terminal is the
    /// fallback for a turn that never produced one (an error, a cancellation,
    /// or an empty response), exactly as the local path's prefill guard is
    /// released from both callbacks.
    ///
    /// The owning worker group id is checked before release
    /// (`apply_event`'s `FirstToken` arm): credit ids are a dense counter from
    /// 0, so a `FirstToken` naming an id this issuer never placed on the
    /// SENDING group is trivially forgeable by any registered group, and would
    /// otherwise drain this set and uncap `prefill_concurrency` fleet-wide.
    awaiting_first_token: BTreeMap<CreditId, u32>,
    /// The run's next global dispatch ordinal.
    ///
    /// Owned here rather than precomputed per phase because a `sessions`- or
    /// `duration`-bounded phase has no fixed request count up front, so no
    /// static base can be accumulated for the phase that follows it. For a run
    /// whose every phase is `requests`-budgeted this produces exactly the bases
    /// a static accumulation would, since such a phase issues its budget
    /// exactly.
    next_dispatch_ordinal: u64,
    /// Remaining roots in a session-bounded ordinary-rate phase. Settlement
    /// waits must see the quota independently of continuation readiness.
    rate_session_roots_remaining: Option<u64>,
    /// Started sessions that still owe an unissued turn; failed nonfinal
    /// terminals abandon that obligation through the same settlement path.
    sessions_with_unsent_turns: u64,
    /// The currently executing phase contributes to run-level counters.
    current_phase_profiling: bool,
    /// Per-phase request-budget and sending state used to distinguish turns
    /// truncation actually removed from turns the stop condition never owed.
    phase_issued: u64,
    phase_request_cap: Option<u64>,
    truncation_reserved_requests: u64,
    phase_sending_open: bool,
    phase_deadline_ns: Option<i64>,
    /// The graph loop the current phase drives, fed by slice reports.
    graph_loop: Option<ActiveGraphLoop>,
    current_phase_adaptive: Option<Rc<AdaptiveScale>>,
    liveness: Option<LivenessPolicy>,
    /// The injected-clock deadline of the next periodic liveness sweep, or
    /// `None` until the first serviced wait installs it one interval out
    /// (matching the oracle sweep task's `immediate=False`, which fires its
    /// first sweep one `STALE_TIME` after start -- pinned aiperf @
    /// 62510dc2b).
    ///
    /// Anchored absolutely and never reset by arriving traffic: a sweep that
    /// rebuilt a fresh `sleep(sweep_interval_ns)` on every serviced event
    /// inside a `biased` select would let a lane kept busy by a surviving
    /// worker group starve the sweep entirely, so `timeout_ns` would stop
    /// bounding eviction latency.
    next_sweep_at_ns: Option<i64>,
    /// The phase index, inbox, and lifetime sample counter of the adaptive
    /// controller currently running, if any. Owned here rather than passed
    /// down because every inbound frame funnels through [`Self::apply_event`],
    /// which has no view of the phase.
    adaptive_windows: Option<AdaptiveWindowRoute>,
    graph_control: Option<super::super::graph_phase_control::GraphPhaseCoordinator>,
    graph_prefill_status: Option<super::super::graph_phase_control::GraphPrefillStatus>,
    /// Immediate liveness notices for the controller's collection and warmup
    /// barriers. Notices are edge-triggered per silent incarnation and drained
    /// continuously by the controller; final outcome accounting is deduplicated.
    eviction_notifications:
        Option<tokio::sync::mpsc::UnboundedSender<super::activation::IssuerEvictionNotice>>,
    /// All-group warmup flush acknowledgements, armed when server metrics is configured.
    warmup_metrics_subscription: Option<crate::distributed::phaser::PhaserSubscription>,
    /// Run cancellation releases a pending acknowledgement without waiting for
    /// controller transport teardown.
    warmup_metrics_cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    /// Current armed, typed warmup measurement cohort, enrolled before START
    /// and retained until its real completion quorum resolves.
    warmup_metrics_cohort: Option<u32>,
    /// The cursor installed for the phase currently running, when that phase
    /// needs one of its own instead of the run-wide [`Self::cursor`].
    ///
    /// `user_centric`, `fixed_schedule` and graph-loop phases do: their
    /// populations are per-phase state with a per-phase lifetime, so they
    /// cannot live in a cursor built once for the whole run. Every other phase
    /// leaves this `None` and draws from the run-wide cursor, whose corpus walk
    /// deliberately spans phase boundaries.
    phase_cursor: Option<Box<dyn ConversationCursor>>,
    /// The corpus shape a per-phase cursor is built over, when the run resolved
    /// one. `None` leaves a `user_centric` phase unable to build its cursor,
    /// which admission has already refused by that point.
    corpus: Option<ControllerCorpus>,
    /// Each worker group member's exact admitted peer plan — derived from that
    /// member's OWN typed partitioned run and bound at spawn — indexed by
    /// worker group id: slot provenance and per-phase unresolved-credit
    /// retention. Empty asserts no plan-bound claim; Connected declarations and
    /// sparse NoRequest state are then range-unchecked by construction.
    peer_plans: Vec<CreditPeerPlan>,
    outcome: IssuerOutcome,
    /// Set only after the ordinary run's final real drain. Any new issuing
    /// operation invalidates it; warmup cancellation never establishes it.
    normal_run_completed: bool,
    /// A best-effort control failure remains disqualifying after its original
    /// cursor is removed. Empty queues cannot reconstruct delivery evidence.
    has_control_failure: bool,
    /// Live `adaptive_window` publication for adaptive phases, when the
    /// controller streams events.
    adaptive_live: Option<crate::phase::execute::adaptive_live::AdaptiveLivePublisher>,
    /// The leased-credit ownership authority for count-bounded phases: grants
    /// transfer every named credit before the Grant frame moves, and only a
    /// worker's fenced attestation (or proven process loss) reclaims. Ordinary
    /// per-credit phases never touch it. No production caller admits a lease
    /// phase today (`admit_lease_phase` is test-only and production admission
    /// carries no credit grants), so this ledger stays empty in a live run.
    lease_ledger: crate::distributed::credit::lease::LeaseLedger,
    /// Independently committed active-phase resources; empty preserves ordinary dispatch.
    lease_admissions: BTreeMap<u32, super::lease::LeasePhaseAdmission>,
    /// Exact retained-record charges until terminal/fenced reconciliation.
    lease_entries: BTreeMap<CreditId, (u32, usize)>,
    /// Observation only: repeated silence may fail a run, never settle authority.
    lease_suspects: std::collections::BTreeSet<u32>,
    lease_last_sweep_ns: Option<i64>,
    /// After the first capacity fallback, this member sends ordinary work only
    /// until the independent next phase, preventing repeated mixed stock cycles.
    lease_ordinary_members: std::collections::BTreeSet<u32>,
    /// Worker-group incarnation replacements admission has fenced and
    /// published, awaiting settlement here; see
    /// [`Self::settle_replaced_incarnations`]. `None` for an issuer with no
    /// admission coupling (unit fixtures, the offered-lane harness), which
    /// drains nothing.
    replaced_incarnations: Option<crate::distributed::run_admission::ReplacedIncarnations>,
    /// Groups whose fenced incarnation this issuer reclaimed while the group
    /// was registered, awaiting the admitted successor's re-announcement. An
    /// unregistered group is invisible to the router's liveness sweep — only
    /// registered workers are staleness candidates — so this bookkeeping is
    /// what lets [`Self::shutdown`] excuse from the collection barriers a
    /// successor that re-admitted and then died before announcing. The drain
    /// tick is retained only as diagnostics context for that record.
    replaced_awaiting_successor: BTreeMap<u32, i64>,
    /// Count of phase boundaries this issuer has fired (one per
    /// [`Self::complete_phase`] call). The boundary broadcast reaches only the
    /// groups registered at that instant, so this count is also the phase
    /// index a re-admitted successor must replay to catch its pipeline up.
    phase_boundaries_fired: u32,
    /// True when the running plan includes a graph phase: graph workloads
    /// catch up through their own directive setup (`BeginGraphPhase`), so the
    /// credit-lane boundary replay would fault their phase setup instead of
    /// rescuing it. Their successor recovery is a separate, recorded gap.
    graph_run: bool,
    /// Re-admitted successors owed a replay of the boundaries in
    /// `0..phase_boundaries_fired`, in rejoin order. Queued by
    /// [`Self::apply_event`]'s `Registered` arm (which has no send lane) and
    /// transferred by [`Self::replay_missed_phase_boundaries`] to the retained
    /// per-peer FIFO before an await. The issue loop and phase-boundary path
    /// drain that FIFO before further placement; suspended/cancelled servicing
    /// cannot lose the original cursor or create a second ambiguous send.
    pending_boundary_replays: std::collections::VecDeque<u32>,
    /// Original ordinary control cursors remain here while their unused peer is
    /// recoverably idle. One FIFO per identity, including replay: cancellation
    /// of a servicing future never discards the real direct/offered owner.
    ordinary_controls: BTreeMap<u32, std::collections::VecDeque<OrdinaryControl>>,
    /// Round-trip probe echoes awaiting a send lane: `(worker group, sequence,
    /// worker send instant)`.
    ///
    /// Queued by [`Self::apply_event`]'s `TimePong` arm, which owns no sink, and
    /// drained by [`Self::drain_time_pongs`]. Unlike a boundary replay, a lost
    /// echo is harmless — the worker's probe times out and the next one retries —
    /// so this drain tolerates cancellation and drops a failed send with a
    /// diagnostic instead of failing the run.
    pending_time_pongs: std::collections::VecDeque<(u32, u64, i64)>,
    /// Echo submissions a pass left unfinished, one per worker group, with the
    /// entry each carries.
    ///
    /// Per peer rather than one global slot: a single slot would let one group
    /// whose lane stays full starve every other group's echo, because each pass
    /// would resume it and return before reaching the others. Kept rather than
    /// dropped so a backpressured peer resumes the *same* submission on the next
    /// pass instead of allocating a second wire sequence for the same echo.
    pending_time_pong_sends: BTreeMap<u32, (u64, i64, super::transport::CreditSend)>,
}

struct OrdinaryControl {
    phase: u32,
    purpose: &'static str,
    send: super::transport::CreditSend,
}

/// Poll one owned credit submission exactly once, without a real waker.
///
/// A `Pending` result means the peer's lane is full. The caller keeps the
/// submission and re-polls it on its next pass, so a wedged worker group cannot
/// stall the issuer's event servicing or its liveness sweep — and because the
/// same submission is resumed rather than re-created, no second wire sequence is
/// allocated for the same frame.
fn poll_send_once(
    send: &mut super::transport::CreditSend,
) -> std::task::Poll<Result<(), super::transport::CreditTransportError>> {
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    send.as_mut().poll(&mut context)
}

impl<S: CreditCommandSink, C: ConversationCursor> ControllerCreditIssuer<S, C> {
    /// Publish liveness evictions immediately so the controller can release
    /// surviving workers' warmup and collection barriers before issuer shutdown.
    pub(crate) fn with_eviction_notifications(
        mut self,
        notifications: tokio::sync::mpsc::UnboundedSender<super::activation::IssuerEvictionNotice>,
    ) -> Self {
        self.eviction_notifications = Some(notifications);
        self
    }

    /// Hold successor credits until every worker group acknowledges warmup finalization.
    pub fn with_warmup_metrics_barrier(
        mut self,
        subscription: crate::distributed::phaser::PhaserSubscription,
    ) -> Self {
        self.warmup_metrics_subscription = Some(subscription);
        self
    }

    /// Release the warmup acknowledgement wait when the run is cancelled.
    pub fn with_warmup_metrics_cancellation(
        mut self,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) -> Self {
        self.warmup_metrics_cancellation = Some(cancellation);
        self
    }

    /// Build an issuer over one dispatcher and one cursor.
    pub fn new(dispatcher: ControllerCreditDispatcher<S>, cursor: C, clock: Rc<dyn Clock>) -> Self {
        Self {
            dispatcher,
            cursor,
            clock,
            utc_anchor: None,
            in_flight: BTreeMap::new(),
            retired_credit_phases: BTreeMap::new(),
            retired_cursors: BTreeMap::new(),
            awaiting_first_token: BTreeMap::new(),
            next_dispatch_ordinal: 0,
            rate_session_roots_remaining: None,
            sessions_with_unsent_turns: 0,
            current_phase_profiling: false,
            phase_issued: 0,
            phase_request_cap: None,
            truncation_reserved_requests: 0,
            phase_sending_open: false,
            phase_deadline_ns: None,
            graph_loop: None,
            current_phase_adaptive: None,
            liveness: None,
            adaptive_live: None,
            next_sweep_at_ns: None,
            adaptive_windows: None,
            graph_control: None,
            graph_prefill_status: None,
            eviction_notifications: None,
            warmup_metrics_subscription: None,
            warmup_metrics_cancellation: None,
            warmup_metrics_cohort: None,
            phase_cursor: None,
            corpus: None,
            peer_plans: Vec::new(),
            outcome: IssuerOutcome::default(),
            normal_run_completed: false,
            has_control_failure: false,
            lease_ledger: crate::distributed::credit::lease::LeaseLedger::new(),
            lease_admissions: BTreeMap::new(),
            lease_entries: BTreeMap::new(),
            lease_suspects: std::collections::BTreeSet::new(),
            lease_last_sweep_ns: None,
            lease_ordinary_members: std::collections::BTreeSet::new(),
            replaced_incarnations: None,
            replaced_awaiting_successor: BTreeMap::new(),
            graph_run: false,
            phase_boundaries_fired: 0,
            pending_boundary_replays: std::collections::VecDeque::new(),
            ordinary_controls: BTreeMap::new(),
            pending_time_pongs: std::collections::VecDeque::new(),
            pending_time_pong_sends: BTreeMap::new(),
        }
    }

    /// Share the issuer's already captured UTC pairing with adaptive artifacts
    /// and phase diagnostics. This must be the same anchor installed on its
    /// router, never an anchor captured on a worker's clock.
    ///
    /// Without an anchor, adaptive artifacts retain runtime coordinates only.
    #[must_use]
    pub fn with_utc_anchor(mut self, anchor: Option<UtcMonotonicAnchor>) -> Self {
        self.utc_anchor = anchor;
        self
    }

    /// Bind one member's independently admitted active phase. Callers must use
    /// the immutable committed flow and a separately allocated inventory, never
    /// Connected worker-thread width or Grant-selected limits.
    pub fn admit_lease_phase(
        &mut self,
        member: u32,
        admission: super::lease::LeasePhaseAdmission,
    ) -> Result<(), CreditIssuerError> {
        admission
            .validate()
            .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?;
        if member >= self.dispatcher.router().worker_group_count()
            || admission.epoch != self.lease_ledger.epoch()
            || !self.in_flight.is_empty()
            || self.lease_ledger.conservation().live != 0
            || self
                .lease_admissions
                .get(&member)
                .is_some_and(|old| admission.phase <= old.phase || admission.epoch < old.epoch)
        {
            return Err(CreditIssuerError::Actuator(
                "lease admission outside a drained phase gate".into(),
            ));
        }
        self.lease_admissions.insert(member, admission);
        Ok(())
    }

    /// Enable graph-specific readiness and directive acknowledgements before registration.
    /// Scheduled issuers reject graph-only events rather than treating them as ordinary liveness.
    pub fn with_graph_control(mut self) -> Result<Self, CreditIssuerError> {
        self.graph_control = Some(
            super::super::graph_phase_control::GraphPhaseCoordinator::new(
                self.dispatcher.router().worker_group_count(),
            )
            .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?,
        );
        Ok(self)
    }

    /// Supply the corpus shape a `user_centric` phase builds its per-phase
    /// population cursor over.
    ///
    /// Required only for a run carrying such a phase; every other run's
    /// conversation addressing lives entirely in the run-wide cursor.
    #[must_use]
    pub fn with_corpus(mut self, corpus: ControllerCorpus) -> Self {
        self.corpus = Some(corpus);
        self
    }

    /// Bind each worker group member's admitted peer plan, indexed by worker
    /// group id: a member's `Connected` declaration and its NoRequest
    /// phase/slot hints become enforceable against its OWN frozen shape, not a
    /// controller-global one. An empty list binds no claim.
    #[must_use]
    pub fn with_peer_plans(mut self, plans: Vec<CreditPeerPlan>) -> Self {
        self.peer_plans = plans;
        self
    }

    /// The cursor the current phase draws from: its own, if it installed one,
    /// else the run-wide one.
    fn cursor_mut(&mut self) -> &mut dyn ConversationCursor {
        match self.phase_cursor.as_mut() {
            Some(cursor) => cursor.as_mut(),
            None => &mut self.cursor,
        }
    }

    /// The same selection, for the read-only queries.
    fn cursor_ref(&self) -> &dyn ConversationCursor {
        match self.phase_cursor.as_ref() {
            Some(cursor) => cursor.as_ref(),
            None => &self.cursor,
        }
    }

    /// Publish each adaptive phase's measurement windows live: this issuer
    /// runs the one adaptive controller that decides for every worker group.
    #[must_use]
    pub fn with_adaptive_live(
        mut self,
        live: crate::phase::execute::adaptive_live::AdaptiveLivePublisher,
    ) -> Self {
        self.adaptive_live = Some(live);
        self
    }

    /// Evict worker groups that stop proving liveness, instead of waiting on
    /// them forever.
    ///
    /// Without this, a worker group that dies mid-run leaves its credits in
    /// flight permanently and the issue loop parks on an inbound event that
    /// cannot arrive. With it, the group is retired through the router's one
    /// worker-removal path, every credit it held gets a terminal
    /// [`CreditReturnKind::WorkerLoss`], and the run completes with the loss
    /// visible in its output.
    #[must_use]
    pub fn with_liveness(mut self, policy: LivenessPolicy) -> Self {
        self.liveness = Some(policy);
        self
    }

    /// Bind the queue admission publishes a worker group to when a
    /// re-admitted successor fences out its predecessor incarnation, so this
    /// issuer fails the displaced incarnation's held credits fast (see
    /// [`Self::settle_replaced_incarnations`]) instead of waiting on liveness
    /// silence that the live successor's own heartbeats would never produce.
    #[must_use]
    pub(crate) fn with_replaced_incarnations(
        mut self,
        replaced: crate::distributed::run_admission::ReplacedIncarnations,
    ) -> Self {
        self.replaced_incarnations = Some(replaced);
        self
    }

    /// The dispatcher, for placement and registration inspection.
    pub fn dispatcher(&self) -> &ControllerCreditDispatcher<S> {
        &self.dispatcher
    }

    /// What the loop has done so far.
    #[must_use]
    pub fn outcome(&self) -> &IssuerOutcome {
        &self.outcome
    }

    /// Credits dispatched and not yet terminated.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// Credits dispatched and not yet observed producing a first token, under a
    /// phase that gates on `prefill_concurrency`. Always `0` for a phase that
    /// does not, which is not tracked.
    #[must_use]
    #[cfg(any(test, feature = "test-util"))]
    pub fn awaiting_first_token(&self) -> usize {
        self.awaiting_first_token.len()
    }

    /// Drain inbound events until `expected` worker groups have reported their
    /// credit lanes up, or `deadline_ns` of clock time elapses.
    ///
    /// The controller must not start issuing before this: placement on a
    /// partially-registered topology would pin early sessions onto whichever
    /// groups happened to connect first and leave the late ones cold for the
    /// whole run, because a sticky binding outlives the imbalance that created
    /// it.
    pub async fn await_worker_groups<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        expected: u32,
        deadline_ns: i64,
    ) -> Result<(), CreditIssuerError> {
        let deadline = self.clock.now_ns().saturating_add(deadline_ns);
        while self.dispatcher.router().registered_worker_groups() < expected {
            let remaining = deadline.saturating_sub(self.clock.now_ns());
            if remaining <= 0 {
                return Err(self.registration_incomplete(expected));
            }
            let sleep = self.clock.clone().sleep(remaining);
            tokio::select! {
                biased;
                frame = source.recv() => match frame? {
                    Some(frame) => self.apply_event(&frame)?,
                    None => return Err(self.registration_incomplete(expected)),
                },
                () = sleep => {
                    return Err(self.registration_incomplete(expected));
                }
            }
        }
        // Every expected group is registered now, but some may have been
        // registered for a while (real registration skew: staggered image
        // pulls, tokenizer downloads, node scale-up). Without this, an
        // early-registered group's liveness clock would already be running
        // against a future `LivenessPolicy` sweep before it has ever been
        // handed a credit, and could be evicted for having done nothing
        // before it was ever asked to.
        self.dispatcher.router_mut().refresh_all_liveness();
        Ok(())
    }

    /// The incomplete-registration error, naming exactly which expected worker
    /// groups never reported so an operator knows which pod, rank or child to
    /// inspect.
    fn registration_incomplete(&self, expected: u32) -> CreditIssuerError {
        let router = self.dispatcher.router();
        CreditIssuerError::RegistrationIncomplete {
            registered: router.registered_worker_groups(),
            expected,
            missing: router.unregistered_worker_group_ids(),
        }
    }

    fn graph_control(
        &self,
    ) -> Result<&super::super::graph_phase_control::GraphPhaseCoordinator, CreditIssuerError> {
        self.graph_control.as_ref().ok_or_else(|| {
            CreditIssuerError::Actuator("graph control was not enabled before registration".into())
        })
    }

    fn graph_directive_recipient_count(&self) -> Result<usize, CreditIssuerError> {
        let remaining = self.graph_control()?.unevicted_group_count();
        if remaining == 0 {
            return Err(CreditIssuerError::Actuator(
                "no worker groups remain for graph directives".into(),
            ));
        }
        Ok(remaining)
    }

    fn validate_graph_authority(&self) -> Result<(), CreditIssuerError> {
        self.graph_directive_recipient_count()?;
        let control = self.graph_control()?;
        if (0..self.dispatcher.router().worker_group_count()).any(|group| {
            !self.dispatcher.router().is_registered(group) && !control.is_evicted(group)
        }) {
            return Err(CreditIssuerError::Actuator(
                "graph directive lost a worker group's authority or frontier".into(),
            ));
        }
        Ok(())
    }

    /// Each peer keeps its original cursor until delivery or absorbing eviction.
    /// Poll all peers so backpressure on one cannot prevent another's setup.
    /// Eviction never settles or replenishes transport inventory: its fenced
    /// direction cannot carry subsequent work, while healthy cursors stay owned.
    async fn submit_graph_directives<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        mut pending: BTreeMap<u32, super::transport::CreditSend>,
    ) -> Result<(), CreditIssuerError> {
        loop {
            self.validate_graph_authority()?;
            let control = self.graph_control()?;
            pending.retain(|group, _| !control.is_evicted(*group));
            if pending.is_empty() {
                return Ok(());
            }
            let next = std::future::poll_fn(|cx| {
                for (group, send) in &mut pending {
                    if let std::task::Poll::Ready(result) = send.as_mut().poll(cx) {
                        return std::task::Poll::Ready((*group, result));
                    }
                }
                std::task::Poll::Pending
            });
            tokio::select! {
                biased;
                (group, result) = next => {
                    pending.remove(&group);
                    result?;
                }
                result = self.service_one_event(source, 0) => result?,
            }
        }
    }

    async fn wait_graph_barrier<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        barrier: super::super::graph_phase_control::GraphBarrier,
    ) -> Result<(), CreditIssuerError> {
        loop {
            // Empty or unexcused topology is never a successful barrier.
            self.validate_graph_authority()?;
            let satisfied = self
                .graph_control()?
                .satisfied(&barrier)
                .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?;
            if satisfied {
                return Ok(());
            }
            self.service_one_event(source, 0).await?;
        }
    }

    async fn graph_node_target<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        phase: u32,
        target: u32,
        root: &std::path::Path,
    ) -> Result<(), CreditIssuerError> {
        let state = self.graph_control.as_mut().ok_or_else(|| {
            CreditIssuerError::Actuator("graph node control is not enabled".into())
        })?;
        if !state.target_changed(target) {
            return Ok(());
        }
        let batch = state
            .prepare_target(target)
            .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?;
        if batch.floor_applied {
            tracing::warn!(phase, authored_target = target, worker_group_limits = ?batch.worker_group_limits,
                effective_configured_capacity = batch.effective_configured_capacity,
                "graph node target uses floored worker-group caps, not exact fleet admission");
        } else {
            tracing::debug!(phase, authored_target = target, worker_group_limits = ?batch.worker_group_limits,
                effective_configured_capacity = batch.effective_configured_capacity, "applying partitioned graph node target");
        }
        self.validate_graph_authority()?;
        let sends = self.dispatcher.graph_prefill_cursors(
            phase,
            batch.generation,
            &batch.worker_group_limits,
        )?;
        self.submit_graph_directives(source, sends).await?;
        self.wait_graph_barrier(
            source,
            super::super::graph_phase_control::GraphBarrier::NodeTargets,
        )
        .await?;
        let status = self
            .graph_control
            .as_mut()
            .ok_or_else(|| CreditIssuerError::Actuator("graph node control disappeared".into()))?
            .finish_target()
            .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?;
        aiperf_results::report::io::report::write_finalized_report_json_under(
            root,
            format!(
                "graph_prefill_status-phase-{phase}-generation-{}.json",
                status.latest.generation
            ),
            &status,
        )
        .map_err(|error| {
            CreditIssuerError::Actuator(format!("writing graph node status: {error}"))
        })?;
        self.graph_prefill_status = Some(status);
        Ok(())
    }

    async fn begin_graph_phase<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        phase_index: u32,
        phase: &IssuerPhase,
    ) -> Result<bool, CreditIssuerError> {
        use super::super::graph_phase_control::{GraphBarrier, GraphPhaseMode};
        let Some(mode) = phase.graph_mode else {
            return Ok(false);
        };
        self.graph_prefill_status = None;
        self.graph_control
            .as_mut()
            .ok_or_else(|| {
                CreditIssuerError::Actuator("graph phase control is not enabled".into())
            })?
            .begin(phase_index, mode);
        self.wait_graph_barrier(source, GraphBarrier::Ready).await?;
        // Refuse an empty topology before writing any new directive status.
        let _ = self.graph_directive_recipient_count()?;
        if mode == GraphPhaseMode::TraceCredits {
            let initial = match &phase.adaptive {
                Some(config)
                    if config.control_variable == AdaptiveControlVariable::PrefillConcurrency =>
                {
                    Some(config.minimum.trunc() as u32)
                }
                _ if phase.prefill_ramp.is_some() => Some(1),
                _ => phase
                    .prefill_concurrency
                    .map(u32::try_from)
                    .transpose()
                    .map_err(|_| {
                        CreditIssuerError::Actuator("graph node target exceeds u32".into())
                    })?,
            };
            if let Some(target) = initial {
                let root = phase.graph_artifact_dir.as_deref().ok_or_else(|| {
                    CreditIssuerError::Actuator(
                        "graph node status has no owned artifact root".into(),
                    )
                })?;
                self.graph_node_target(source, phase_index, target, root)
                    .await?;
            }
        }
        self.validate_graph_authority()?;
        let sends = self.dispatcher.graph_phase_start_cursors(phase_index)?;
        self.submit_graph_directives(source, sends).await?;
        if mode == GraphPhaseMode::WarmupDirective {
            tracing::info!(
                phase = phase_index,
                credits = 0,
                "starting graph warmup directive without credit issuance"
            );
            self.wait_graph_barrier(source, GraphBarrier::Warmup)
                .await?;
            let groups = self.dispatcher.router().worker_group_count();
            let partition = |target: Option<usize>| -> Result<Option<Vec<u32>>, CreditIssuerError> {
                target
                    .map(|value| {
                        let value = u32::try_from(value).map_err(|_| {
                            CreditIssuerError::Actuator("warmup target exceeds u32".into())
                        })?;
                        Ok((0..groups)
                            .map(|group| {
                                aiperf_core::model::distributed::owned_slot_cap(
                                    value, group, groups,
                                )
                            })
                            .collect())
                    })
                    .transpose()
            };
            let session_caps = partition(phase.concurrency)?;
            let node_caps = partition(phase.prefill_concurrency)?;
            let control = self.graph_control()?;
            let session_sum = session_caps
                .as_ref()
                .map(|caps| control.effective_capacity(caps));
            let node_sum = node_caps
                .as_ref()
                .map(|caps| control.effective_capacity(caps));
            let floor = phase
                .concurrency
                .is_some_and(|target| control.has_floored_active_slots(target as u32))
                || phase
                    .prefill_concurrency
                    .is_some_and(|target| control.has_floored_active_slots(target as u32));
            if floor {
                tracing::warn!(phase = phase_index, session_caps = ?session_caps, node_caps = ?node_caps,
                "graph warmup directive uses floored autonomous worker-group targets, not exact fleet caps");
            }
            let status = serde_json::json!({
                "phase": phase_index, "work": "autonomous_warmup_directive", "credits": 0,
                "capacity_scope": "surviving_worker_groups_at_warmup_acknowledgement",
                "evicted_worker_group_ids": control.evicted_worker_group_ids(),
                "exact_fleet_admission": false, "session_concurrency_target": phase.concurrency,
                "worker_group_session_caps": session_caps, "effective_configured_session_capacity": session_sum,
                "node_prefill_target": phase.prefill_concurrency, "worker_group_node_caps": node_caps,
                "effective_configured_node_capacity": node_sum, "floor_applied": floor,
            });
            let root = phase.graph_artifact_dir.as_deref().ok_or_else(|| {
                CreditIssuerError::Actuator("warmup status has no owned artifact root".into())
            })?;
            aiperf_results::report::io::report::write_finalized_report_json_under(
                root,
                format!("graph_warmup_directive-phase-{phase_index}.json"),
                &status,
            )
            .map_err(|error| {
                CreditIssuerError::Actuator(format!("writing graph warmup status: {error}"))
            })?;
            tracing::info!(
                phase = phase_index,
                credits = 0,
                surviving_worker_groups = control.unevicted_group_count(),
                evicted_worker_group_ids = ?control.evicted_worker_group_ids(),
                "graph warmup directive finalized every surviving worker-group frontier"
            );
            return Ok(true);
        }
        Ok(false)
    }

    /// Finalize only after adaptive assessment, the phase-complete submission
    /// and the optional metrics gate. All can observe a later membership loss.
    fn finalize_graph_phase_status(
        &mut self,
        phase_index: u32,
        phase: &IssuerPhase,
    ) -> Result<(), CreditIssuerError> {
        if phase.graph_mode.is_some() {
            self.validate_graph_authority()?;
        }
        // Preserve generation history, but never publish the phase summary as
        // full capacity after losing a member since the last target applied.
        if let Some(mut status) = self.graph_prefill_status.take() {
            self.graph_control()?.finalize_status(&mut status);
            let root = phase.graph_artifact_dir.as_deref().ok_or_else(|| {
                CreditIssuerError::Actuator("graph node status has no owned artifact root".into())
            })?;
            aiperf_results::report::io::report::write_finalized_report_json_under(
                root,
                format!("graph_prefill_status-phase-{phase_index}.json"),
                &status,
            )
            .map_err(|error| {
                CreditIssuerError::Actuator(format!("writing final graph node status: {error}"))
            })?;
        }
        Ok(())
    }

    /// Run every phase in order, returning once the last one has issued its
    /// budget and every credit it issued has terminated.
    ///
    /// Each phase is followed by a
    /// [`PhaseComplete`](super::protocol::ControllerCreditCommand::PhaseComplete)
    /// broadcast, including the last one. That is what ends a credit-driven
    /// worker group's per-phase workload: without it, phase 0's workload would
    /// keep draining the lane and swallow every later phase's credits (see
    /// [`Self::complete_phase`]). The broadcast follows the phase's final
    /// issued credit on the ordered lane. A seamless predecessor retains its
    /// terminal ownership while the successor issues; all credits drain before
    /// this method returns.
    ///
    /// `phases` is indexed from zero and that index is what travels on the
    /// wire, so `phases` must be the executed (lowered) phase list, including
    /// any warmup phase the lowering synthesizes, in execution order — the
    /// same lowered list every worker group indexes.
    pub async fn run<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        phases: &[IssuerPhase],
    ) -> Result<IssuerOutcome, CreditIssuerError> {
        self.normal_run_completed = false;
        self.graph_run = phases.iter().any(|phase| phase.graph_mode.is_some());
        for (index, phase) in phases.iter().enumerate() {
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            self.run_phase(source, index, phase).await?;
            self.complete_phase(source, index).await?;
            match self.await_warmup_metrics_barrier(source, phase).await {
                Ok(()) => {}
                Err(CreditIssuerError::Cancelled) => return Ok(self.outcome.clone()),
                Err(error) => return Err(error),
            }
            self.finalize_graph_phase_status(index, phase)?;
        }
        // Completion is emitted once per phase at issuance end. Overlapping
        // return owners remain live until this single run-wide terminal barrier.
        while !self.in_flight.is_empty() {
            self.service_one_event(source, 0).await?;
        }
        self.finalize_ordinary_controls(source).await?;
        self.normal_run_completed = true;
        Ok(self.outcome.clone())
    }

    fn enroll_warmup_metrics_cohort<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        phase_index: u32,
        phase: &IssuerPhase,
    ) -> Result<(), CreditIssuerError> {
        if !phase.is_warmup || self.warmup_metrics_subscription.is_none() {
            self.warmup_metrics_cohort = None;
            return Ok(());
        }
        if self.warmup_metrics_cohort == Some(phase_index) {
            return Ok(());
        }
        self.drain_ready_credit_events(source)?;
        self.warmup_metrics_cohort = Some(phase_index);
        // These identities already crossed the two-observation loss frontier.
        // Reconcile a queued return first, then promote only a still-absent
        // member whose real sidecar authority this cohort would otherwise owe.
        let absent: Vec<_> = self
            .outcome
            .idle_evicted_worker_groups
            .iter()
            .copied()
            .filter(|group| !self.dispatcher.router().is_registered(*group))
            .collect();
        for group in absent {
            self.outcome
                .idle_evicted_worker_groups
                .retain(|member| *member != group);
            if !self.outcome.evicted_worker_groups.contains(&group) {
                self.outcome.evicted_worker_groups.push(group);
            }
            self.publish_terminal_measurement_loss(group, 0, false)?;
        }
        Ok(())
    }

    fn publish_terminal_measurement_loss(
        &mut self,
        worker_group_id: u32,
        placed: u64,
        is_idle: bool,
    ) -> Result<(), CreditIssuerError> {
        self.dispatcher
            .router_mut()
            .fence_worker_group_reconnection(worker_group_id)
            .map_err(CreditTransportError::from)?;
        self.dispatcher
            .sink_mut()
            .retire_worker_group(worker_group_id)?;
        self.has_control_failure |= self
            .ordinary_controls
            .get(&worker_group_id)
            .is_some_and(|queue| !queue.is_empty());
        self.ordinary_controls.remove(&worker_group_id);
        if let Some(notifications) = self.eviction_notifications.as_ref() {
            let _ = notifications.send(super::activation::IssuerEvictionNotice {
                worker_group_id,
                placed,
                is_idle,
            });
        }
        Ok(())
    }

    async fn await_warmup_metrics_barrier<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        phase: &IssuerPhase,
    ) -> Result<(), CreditIssuerError> {
        if !phase.is_warmup {
            return Ok(());
        }
        let Some(mut subscription) = self.warmup_metrics_subscription.take() else {
            return Ok(());
        };
        tracing::debug!(phase = %phase.name, "controller awaiting server-metrics warmup finalization");
        // The subscription must not borrow self while the event lane drives
        // sweeps. Keep one gate future alive across every serviced event, then
        // restore its replay state on success, cancellation and error alike.
        let result = async {
            let gate = crate::kernel::distributed_hooks::server_metrics_warmup_gate(&phase.name);
            let release = subscription.await_phase_advance(&gate);
            let cancellation = self.warmup_metrics_cancellation.clone();
            let cancelled = async move {
                match cancellation {
                    Some(cancellation) => cancellation.cancelled().await,
                    None => std::future::pending().await,
                }
            };
            tokio::pin!(release);
            tokio::pin!(cancelled);
            loop {
                if phase.graph_mode.is_some() {
                    self.validate_graph_authority()?;
                }
                tokio::select! {
                    biased;
                    () = &mut cancelled => break Err(CreditIssuerError::Cancelled),
                    result = &mut release => break result.map(|_| ()).map_err(|error| {
                        CreditIssuerError::BarrierClosed(format!("phase {:?}: {error}", phase.name))
                    }),
                    result = self.service_one_event(source, 0) => result?,
                }
            }
        }
        .await;
        self.warmup_metrics_subscription = Some(subscription);
        self.warmup_metrics_cohort = None;
        result
    }

    /// Tell every registered worker group that `phase` has finished.
    ///
    /// Public because a caller driving [`Self::run_phase`] directly (rather
    /// than [`Self::run`]) owns the boundary itself, and because the boundary
    /// is a protocol obligation rather than an optimisation: a credit-driven
    /// worker group's phase-`phase` workload does not end until it arrives.
    pub async fn complete_phase<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        phase: u32,
    ) -> Result<(), CreditIssuerError> {
        self.normal_run_completed = false;
        self.phase_sending_open = false;
        // A rejoin that queued a replay during the phase's drain must catch up
        // before this broadcast: the successor missed every earlier boundary
        // and is not yet owed this one through the replay (the count advances
        // below), so its pipeline walks 0..phase here and takes this boundary
        // live with the rest of the roster.
        self.replay_missed_phase_boundaries(source).await?;
        // Count the boundary BEFORE the broadcast: the count means "fired or
        // in flight", so a successor re-announcing while the broadcast is
        // being serviced (it missed the roster snapshot) is still owed a
        // replay that includes this phase. Incrementing after the await would
        // re-open the phase-ahead fault for exactly that window.
        self.phase_boundaries_fired += 1;
        if self.graph_run {
            self.validate_graph_authority()?;
            let sends = self.dispatcher.phase_complete_cursors(phase)?;
            return self.submit_graph_directives(source, sends).await;
        }
        let sends = self.dispatcher.phase_complete_cursors(phase)?;
        self.queue_ordinary_controls(sends, phase, "phase boundary");
        self.service_ordinary_controls(source).await?;
        // A rejoin serviced DURING the broadcast missed the roster snapshot
        // and is owed this boundary too (the count already includes it); if
        // this was the last phase, no later issue loop would ever drain it.
        self.replay_missed_phase_boundaries(source).await?;
        Ok(())
    }

    /// Flush the active graph window on every non-evicted group and wait for
    /// those same groups' acknowledgements before final assessment.
    async fn flush_graph_window<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        phase_index: u32,
    ) -> Result<(), CreditIssuerError> {
        self.graph_control
            .as_mut()
            .ok_or_else(|| CreditIssuerError::Actuator("graph control disappeared".into()))?
            .request_window_flush()
            .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?;
        self.validate_graph_authority()?;
        let sends = self.dispatcher.graph_window_flush_cursors(phase_index)?;
        self.submit_graph_directives(source, sends).await?;
        self.wait_graph_barrier(
            source,
            super::super::graph_phase_control::GraphBarrier::Windows,
        )
        .await
    }

    /// Issue one phase and drain it unless its successor permits seamless
    /// handoff and it has no payload, warmup, assessment or lease barrier.
    /// Outstanding predecessors remain charged to the global admission caps.
    ///
    /// The bounds compose: a phase carrying more than one stops issuing at
    /// whichever binds first, which is what the local scheduled path's ordered
    /// `StopChecker` does with the same three conditions.
    ///
    /// `phase_index` is the phase's zero-based position in the run's executed
    /// (lowered) list — the same ordinal [`Self::complete_phase`] broadcasts. It is taken
    /// rather than inferred because the lane is shared for the whole run: an
    /// adaptive window report is stamped with the phase that produced it, and
    /// without the index here a report still in flight across a boundary would
    /// be folded into the next phase's first assessment.
    pub async fn run_phase<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        phase_index: u32,
        phase: &IssuerPhase,
    ) -> Result<(), CreditIssuerError> {
        self.normal_run_completed = false;
        self.enroll_warmup_metrics_cohort(source, phase_index, phase)?;
        // Close any cancellation drain window a previous phase opened before
        // this phase issues anything, mirroring Python's `begin_phase`.
        // Cancellation is run-global while a
        // phase is not, so without this a warmup that escalated to
        // cancellation would keep suppressing this phase's anomaly reporting
        // for as long as its drain window ran.
        self.dispatcher.router_mut().begin_phase();
        self.current_phase_profiling = phase.profiling;
        self.dispatcher
            .router_mut()
            .set_execution_phase(phase_index, phase.profiling);
        self.phase_cursor = None;
        if self.begin_graph_phase(source, phase_index, phase).await? {
            return Ok(());
        }
        if let Some(name) = &phase.full_pass {
            // A fixed schedule owns a cursor over its offset-filtered corpus;
            // realigning the shared run-wide sampler would neither advance that
            // cursor nor describe this phase's population.
            if phase.fixed_schedule.is_none() {
                let corpus = self.corpus.as_ref().ok_or_else(|| {
                    CreditIssuerError::CursorSource(anyhow::anyhow!(
                        "sessions: all requires the admitted corpus draw"
                    ))
                })?;
                corpus
                    .draw
                    .borrow_mut()
                    .start_full_pass()
                    .map_err(CreditIssuerError::CursorSource)?;
            }
            tracing::info!(
                "Phase {}: sessions=all, running one full pass over {} conversations",
                name,
                aiperf_core::fsio::number_format::comma_u64(phase.sessions.unwrap_or(0))
            );
        }
        let phase_start_ns = self.clock.now_ns();
        // Project phase timing from the same run-scoped pairing as dispatch
        // and adaptive artifacts; diagnostics must never recapture wall time.
        if tracing::enabled!(target: "aiperf_timing_anchor", tracing::Level::DEBUG) {
            match self.utc_anchor {
                Some(anchor) => match anchor.utc_ns_at(phase_start_ns) {
                    Ok(phase_start_utc_ns) => {
                        tracing::debug!(
                            target: "aiperf_timing_anchor",
                            phase_index,
                            phase_start_ns,
                            phase_start_utc_ns,
                            anchor_uncertainty_ns = anchor.uncertainty_ns,
                            process_id = std::process::id(),
                            "phase timing anchor"
                        );
                    }
                    Err(error) => {
                        tracing::debug!(
                            target: "aiperf_timing_anchor",
                            phase_index,
                            phase_start_ns,
                            error = %error,
                            "phase timing anchor unavailable"
                        );
                    }
                },
                None => {
                    tracing::debug!(
                        target: "aiperf_timing_anchor",
                        phase_index,
                        phase_start_ns,
                        "phase timing anchor unavailable: issuer has no UTC pairing"
                    );
                }
            }
        }
        let deadline_ns = phase
            .duration_ns
            .map(|duration_ns| phase_start_ns.saturating_add(duration_ns));
        self.phase_issued = 0;
        self.phase_request_cap = phase.requests;
        self.truncation_reserved_requests = 0;
        self.phase_sending_open = true;
        self.phase_deadline_ns = deadline_ns;
        let mut pacer = PhasePacer::for_phase(phase)?;
        // A `user_centric` phase owns its arrival timing in a population cursor
        // seeded from THIS phase's start. The population is phase-scoped: a
        // second `user_centric` phase seeds a fresh one rather than inheriting
        // a half-drained population from the first.
        //
        // Cleared unconditionally first, not merely on exit: a phase that
        // installs no cursor of its own must draw from the run-wide one, never
        // from the previous phase's retired population. This is the only
        // clearing this field gets -- an early return or `?` below can leave
        // it `Some` on this call's own exit, which is harmless only because
        // the NEXT `run_phase` clears it again before deciding whether to
        // install its own.
        self.phase_cursor = None;
        let user_pool = match phase.user_centric.as_ref() {
            Some(shape) => {
                let corpus = self.corpus.clone().ok_or_else(|| {
                    CreditIssuerError::Actuator(
                        "a user_centric phase needs the run's corpus turn counts to seed its \
                         population, and this issuer was built without them"
                            .to_owned(),
                    )
                })?;
                let cursor = super::super::user_centric_cursor::UserCentricCursor::new(
                    shape,
                    corpus,
                    self.clock.clone(),
                    phase_index,
                    phase_start_ns,
                )?;
                let pool = cursor.pool();
                self.phase_cursor = Some(Box::new(cursor));
                Some(pool)
            }
            None => None,
        };
        // Subscribe before synchronous actuator initialization so its initial
        // assignment remains unseen and consumes the oracle's replacement draw.
        let mut rate_changes = pacer
            .intervals()
            .and_then(|intervals| intervals.borrow().rate_changes());
        // Spawned here, and dropped (aborting every driver task) on every exit
        // path below, so a phase's actuators live exactly as long as the phase.
        let mut actuators = PhaseActuators::start(
            phase,
            &self.clock,
            self.utc_anchor,
            pacer.intervals(),
            user_pool.clone(),
            self.adaptive_live.as_ref(),
        )?;
        if let Some(schedule) = phase.fixed_schedule.as_ref() {
            self.phase_cursor = Some(Box::new(
                super::super::fixed_schedule_cursor::FixedScheduleCursor::new(
                    schedule.clone(),
                    self.clock.clone(),
                    phase_start_ns,
                    self.corpus
                        .as_ref()
                        .and_then(ControllerCorpus::marker_allocator),
                )?
                .with_session_limit(actuators.concurrency.clone()),
            ));
        }
        // A `user_centric` phase's authored `concurrency` is its session pool,
        // read from the same actuator cell a `concurrency_ramp` drives.
        if let Some(facts) = phase.graph_loop.as_ref() {
            // WARMUP and PROFILING are separate issuer phases over one lane
            // frontier: primer credit indices and cursor advances survive the
            // phase boundary, just as they do in the single-process driver.
            let lanes = match self.graph_loop.take() {
                Some(active) => active.lanes,
                None => Rc::new(RefCell::new(
                    super::super::graph_loop_cursor::GraphLoopLanes::new(facts)?,
                )),
            };
            if !phase.is_warmup {
                lanes.borrow().reopen_for_profiling()?;
            }
            tracing::info!(
                component = "distributed_credit",
                phase = phase_index,
                lanes = lanes.borrow().lane_count(),
                "the controller drives the agentperf-v2 graph loop's lanes across worker groups"
            );
            self.phase_cursor = Some(Box::new(
                super::super::graph_loop_cursor::GraphLoopCursor::new(
                    lanes.clone(),
                    phase.is_warmup,
                ),
            ));
            self.graph_loop = Some(ActiveGraphLoop {
                phase: phase_index,
                lanes,
                is_warmup: phase.is_warmup,
                finish_sent: false,
            });
        } else {
            self.graph_loop = None;
        }
        if let Some(pool) = user_pool.as_ref() {
            pool.bind_session_limit(actuators.concurrency.clone());
        }
        // Where this phase's inbound window reports land. Set before the first
        // event can be serviced and cleared on every exit below, so a report
        // that crosses a phase boundary is discarded rather than folded into
        // the next phase's controller.
        self.current_phase_adaptive = actuators
            .adaptive
            .as_ref()
            .map(|adaptive| adaptive.scale.clone());
        self.adaptive_windows = actuators.adaptive.as_ref().map(|adaptive| {
            (
                phase_index,
                adaptive.inbox.clone(),
                adaptive.folded_samples.clone(),
            )
        });

        // Only an independently admitted active phase may carry lease traffic.
        // Shape alone never enables it, and there is no parallel issuance engine.
        let lease_mode = self
            .lease_admissions
            .values()
            .any(|admitted| admitted.phase == phase_index);
        if lease_mode
            && (!Self::lease_eligible(phase)
                || self.lease_admissions.len()
                    != self.dispatcher.router().worker_group_count() as usize
                || self
                    .lease_admissions
                    .values()
                    .any(|admitted| admitted.phase != phase_index))
        {
            return Err(CreditIssuerError::Actuator(
                "lease phase lacks complete eligible independent admission".into(),
            ));
        }
        self.lease_ordinary_members.clear();
        let mut pending_leases = BTreeMap::<u32, Vec<super::protocol::CreditDispatch>>::new();

        let mut census = census::IssuanceCensus::default();
        let terminal_baseline = self.outcome.settled();
        let mut issued: u64 = 0;
        let mut sessions_started: u64 = 0;
        self.sessions_with_unsent_turns = 0;
        // Worker groups build fresh per-phase state, so a continuation the
        // previous phase released after its request cap or deadline closed has
        // nothing parked to run; issuing it would only be refused. Their
        // sessions will never route another turn, so release the sticky roots
        // and active-session charges that would otherwise skew placement.
        for session in self.cursor.discard_released_continuations() {
            if let Err(error) = self.dispatcher.router_mut().release_session(&session) {
                tracing::error!(%error, ?session, "releasing a discarded continuation's session");
            }
        }
        let ordinary_rate = phase.rate_per_sec.is_some()
            && phase.user_centric.is_none()
            && phase.fixed_schedule.is_none()
            && phase.graph_mode.is_none()
            && phase.arrival.pattern != ArrivalPattern::ConcurrencyBurst;
        self.rate_session_roots_remaining = if ordinary_rate { phase.sessions } else { None };
        let max_catchup_ns = if ordinary_rate {
            aiperf_workloads::timing::arrival::max_catchup_ns_from_environment()
                .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?
        } else {
            0
        };
        // The oracle draws the first interval, then caches one new root before
        // waiting. Skipped ticks consume intervals, never a fresh corpus draw.
        let mut rate_target_ns = if ordinary_rate {
            pacer
                .draw_interval_ns()
                .map(|interval| phase_start_ns.saturating_add(interval))
        } else {
            None
        };
        let mut cached_root = if ordinary_rate {
            Some(self.cursor_mut().next_new_session()?.ok_or_else(|| {
                CreditIssuerError::Actuator(
                    "request-rate cursor has no new-session lookahead".into(),
                )
            })?)
        } else {
            None
        };

        loop {
            // Ready returns and sends can sustain issuance without ever parking
            // in service_one_event. Liveness still runs on its absolute cadence.
            if let Some(policy) = self.liveness {
                self.sweep_if_due(source, policy)?;
            }
            // A re-admitted successor's boundary replay precedes any further
            // credit issuance: the drain at the top of `service_one_event`
            // alone is not enough, because `submit_servicing`'s biased select
            // can complete a ready credit send without servicing the event
            // that queued the replay. Issuance only happens through this loop,
            // so draining here keeps the lane order replay-then-credits.
            self.replay_missed_phase_boundaries(source).await?;
            if phase.graph_mode.is_some()
                && let Some(cap) = actuators.prefill_concurrency.get()
            {
                let target = u32::try_from(cap).map_err(|_| {
                    CreditIssuerError::Actuator("graph node target exceeds u32".into())
                })?;
                let root = phase.graph_artifact_dir.as_deref().ok_or_else(|| {
                    CreditIssuerError::Actuator(
                        "graph node status has no owned artifact root".into(),
                    )
                })?;
                self.graph_node_target(source, phase_index, target, root)
                    .await?;
            }
            // The adaptive controller's terminal decision is a stop condition
            // of the same standing as the request budget and the deadline: once
            // it asks the issuer to stop sending, the phase issues nothing more
            // and drains what it placed. This is the controller-owned twin of
            // the local path's `IssuanceGate`.
            let adaptive_admits = actuators
                .adaptive
                .as_ref()
                .is_none_or(|adaptive| !adaptive.scale.should_stop_sending());
            // A decision that entered `sustain` must reach the worker groups,
            // which are the only side holding the per-request start timestamps
            // the cutoff filters on. Checked here rather than from the
            // assessment task because broadcasting needs the dispatcher, which
            // belongs to this one `&mut self` loop.
            if let Some(adaptive) = actuators.adaptive.as_ref()
                && adaptive.sustain_requested.replace(false)
            {
                self.broadcast_adaptive_sustain(source, phase_index).await?;
            }
            let within_budget = phase.requests.is_none_or(|budget| issued < budget);
            let within_deadline =
                deadline_ns.is_none_or(|deadline_ns| self.clock.now_ns() < deadline_ns);
            let session_plan_sent = self.rate_session_plan_sent();
            let owes_work =
                within_budget && within_deadline && adaptive_admits && !session_plan_sent;
            self.phase_sending_open = owes_work;
            self.finish_graph_loop_if_due(source, owes_work).await?;
            let admission = CursorAdmission {
                new_sessions: phase.sessions.is_none_or(|bound| sessions_started < bound),
            };
            // Read from the actuator cells, not the authored fields: a ramp
            // retargets these mid-phase and this is the read that has to see
            // it. Without a ramp the cell holds the authored value unchanged
            // for the whole phase.
            let admits = actuators
                .concurrency
                .get()
                .is_none_or(|cap| self.in_flight.len() < cap)
                && (phase.graph_mode.is_some()
                    || actuators
                        .prefill_concurrency
                        .get()
                        .is_none_or(|cap| self.awaiting_first_token.len() < cap));
            let remaining = phase
                .requests
                .map_or(0, |budget| budget.saturating_sub(issued));

            if (!owes_work || !admits) && !pending_leases.is_empty() {
                self.flush_lease_records(source, &mut pending_leases, remaining)
                    .await?;
                // Submission may have serviced early terminals. Re-read every
                // global gate rather than acting on the pre-flush snapshot.
                continue;
            }
            let handoff = phase.seamless_to_next
                && phase.drain_requirement() == DrainRequirement::None
                && !lease_mode;
            if !owes_work && (handoff || self.in_flight.is_empty()) {
                break;
            }

            if owes_work && (ordinary_rate || admits) {
                let next = if ordinary_rate {
                    let target = rate_target_ns.ok_or_else(|| {
                        CreditIssuerError::Actuator("ordinary rate has no arrival target".into())
                    })?;
                    let target = aiperf_workloads::timing::arrival::bounded_reanchor_target(
                        target,
                        self.clock.now_ns(),
                        max_catchup_ns,
                    );
                    let target = self
                        .pace_rate_until(source, target, deadline_ns, &mut pacer, &mut rate_changes)
                        .await?;
                    if self.rate_session_plan_sent() {
                        continue;
                    }
                    if deadline_ns.is_none_or(|deadline| self.clock.now_ns() < deadline) {
                        census.attempted(target, self.clock.now_ns());
                    }
                    // Advance BEFORE admission, including cap-full and final ticks.
                    rate_target_ns = pacer
                        .draw_interval_ns()
                        .map(|interval| target.saturating_add(interval));
                    // Overdue/rounded-zero ticks must let workers release slots
                    // and then apply ready returns before choosing a continuation.
                    tokio::task::yield_now().await;
                    for _ in 0..64 {
                        tokio::select! {
                            biased;
                            frame = source.recv() => match frame? {
                                Some(frame) => self.apply_event(&frame)?,
                                None => return Err(CreditIssuerError::LaneClosed { outstanding: self.in_flight.len(), remaining }),
                            },
                            () = std::future::ready(()) => break,
                        }
                    }
                    if deadline_ns.is_some_and(|deadline| self.clock.now_ns() >= deadline)
                        || actuators
                            .adaptive
                            .as_ref()
                            .is_some_and(|adaptive| adaptive.scale.should_stop_sending())
                    {
                        continue;
                    }
                    if let Some(continuation) = self.cursor_mut().next_credit(CursorAdmission {
                        new_sessions: false,
                    })? {
                        if continuation.turn_index == 0 {
                            return Err(CreditIssuerError::Actuator(
                                "request-rate continuation queue contained a root".into(),
                            ));
                        }
                        // A selected continuation owns this tick. Unlike a new root,
                        // it waits for prefill without consuming more arrival slots.
                        while actuators
                            .prefill_concurrency
                            .get()
                            .is_some_and(|cap| self.awaiting_first_token.len() >= cap)
                            && deadline_ns.is_none_or(|deadline| self.clock.now_ns() < deadline)
                            && actuators
                                .adaptive
                                .as_ref()
                                .is_none_or(|adaptive| !adaptive.scale.should_stop_sending())
                        {
                            let clock = self.clock.clone();
                            let deadline = async {
                                match deadline_ns {
                                    Some(deadline) => {
                                        let remaining_ns = deadline.saturating_sub(clock.now_ns());
                                        clock.sleep(remaining_ns).await
                                    }
                                    None => std::future::pending().await,
                                }
                            };
                            let raised = actuators.admission_raised.clone();
                            let scale = actuators
                                .adaptive
                                .as_ref()
                                .map(|adaptive| adaptive.scale.clone());
                            tokio::select! {
                                result = self.service_one_event(source, remaining) => result?,
                                () = raised.notified() => {},
                                () = deadline => {},
                                () = async {
                                    match scale {
                                        Some(scale) => scale.wait_until_stop_sending().await,
                                        None => std::future::pending().await,
                                    }
                                } => {},
                            }
                        }
                        if deadline_ns.is_some_and(|deadline| self.clock.now_ns() >= deadline)
                            || actuators
                                .adaptive
                                .as_ref()
                                .is_some_and(|adaptive| adaptive.scale.should_stop_sending())
                        {
                            self.cursor_mut().return_unplaced(continuation);
                            continue;
                        }
                        Some(continuation)
                    } else if admission.new_sessions {
                        // Re-read caps after the paced wait; returns and actuator
                        // changes may have changed admission since this iteration began.
                        let root_admitted = actuators
                            .concurrency
                            .get()
                            .is_none_or(|cap| self.in_flight.len() < cap)
                            && actuators
                                .prefill_concurrency
                                .get()
                                .is_none_or(|cap| self.awaiting_first_token.len() < cap);
                        if !root_admitted {
                            tokio::task::yield_now().await;
                            continue;
                        }
                        cached_root.take()
                    } else {
                        None
                    }
                } else {
                    self.cursor_mut().next_credit(admission)?
                };
                let Some(planned) = next else {
                    if ordinary_rate {
                        if self.in_flight.is_empty() {
                            break;
                        }
                        // A session quota does not stop the arrival clock while
                        // earlier turns are still waiting to release continuations.
                        tokio::task::yield_now().await;
                        continue;
                    }
                    if !pending_leases.is_empty() {
                        self.flush_lease_records(source, &mut pending_leases, remaining)
                            .await?;
                        continue;
                    }
                    // A cursor that owns its own arrival timing can be idle now
                    // and still owe work later, with nothing in flight to wake
                    // it — a `user_centric` population between turns is exactly
                    // that. Sleeping to its next due instant (while still
                    // servicing inbound events) is what keeps such a phase from
                    // being mistaken for a finished one by the checks below.
                    if let Some(ready_ns) = self
                        .cursor_ref()
                        .ready_at_ns(admission)
                        .filter(|ready_ns| *ready_ns > self.clock.now_ns())
                    {
                        // Never past the phase deadline: a duration-bounded
                        // phase must stop issuing at its boundary rather than
                        // sleep through it waiting on work it may no longer do.
                        let wake_ns =
                            deadline_ns.map_or(ready_ns, |deadline_ns| ready_ns.min(deadline_ns));
                        // An adaptive `users` scale-up pushes spawn slots that
                        // are due immediately, which is strictly earlier than
                        // the instant this wait was computed for. Without the
                        // wake, a population sitting on a long `turn_gap` would
                        // not act on the decision until its next turn came due.
                        let raised = actuators.admission_raised.clone();
                        tokio::select! {
                            biased;
                            result = self.pace_until(source, wake_ns) => result?,
                            () = raised.notified() => {}
                        }
                        continue;
                    }
                    // Nothing is ready now. Only a settlement can change that,
                    // and only if something is in flight to settle.
                    if self.in_flight.is_empty()
                        || !self.cursor_ref().may_yield_after_a_settlement()
                    {
                        break;
                    }
                    self.service_one_event(source, remaining).await?;
                    continue;
                };

                if !ordinary_rate && let Some(fire_ns) = pacer.fire_ns(phase_start_ns, issued) {
                    let fire_ns = self
                        .pace_rate_until(
                            source,
                            fire_ns,
                            deadline_ns,
                            &mut pacer,
                            &mut rate_changes,
                        )
                        .await?;
                    if let PhasePacer::Renewal { cumulative_ns, .. } = &mut pacer {
                        *cumulative_ns = fire_ns.saturating_sub(phase_start_ns);
                    }
                    // Pacing is where a duration-bounded phase spends most of
                    // its time, so the deadline has to be re-read on the way
                    // out: the arrival slot this credit was waiting for may now
                    // sit outside the phase. The pacer is index-addressed, so
                    // the slot is not consumed and the credit goes back to the
                    // cursor untouched.
                    if deadline_ns.is_some_and(|deadline_ns| self.clock.now_ns() >= deadline_ns) {
                        self.cursor_mut().return_unplaced(planned);
                        continue;
                    }
                }

                let starts_session = planned.turn_index == 0;
                let is_final_turn = planned.is_final_turn;
                let request = IssueCredit {
                    cache_bust: planned.cache_bust.clone(),
                    x_correlation_id: planned.x_correlation_id.clone(),
                    // DAG child placement (FORK-refcount work) is not produced
                    // by this issuer; a root turn is all it emits.
                    parent_correlation_id: None,
                    conversation_index: planned.conversation_index,
                    turn_index: planned.turn_index,
                    is_final_turn: planned.is_final_turn,
                    has_forks: false,
                    dispatch_ordinal: self.next_dispatch_ordinal,
                    phase_credit_index: issued,
                    // The local executor has no `no_request` producer and
                    // neither does this issuer; see the centralized-routing
                    // record's "Future requirements".
                    no_request: false,
                    agentic: planned.agentic.clone(),
                    graph_loop: planned.graph_loop,
                };
                // Pacing above services events: a rejoin that queued a replay
                // during this iteration's wait must drain before this credit
                // routes, or the credit overtakes the replay on the lane.
                self.replay_missed_phase_boundaries(source).await?;
                let mut leased_record = None;
                let issuance = if lease_mode {
                    self.dispatcher
                        .router_mut()
                        .route(&request)
                        .map_err(CreditTransportError::from)
                        .and_then(|placement| match placement {
                            super::router::CreditPlacement::Dispatch(frame) => {
                                let super::protocol::ControllerCreditCommand::Credit(record) =
                                    frame.command
                                else {
                                    return Err(CreditTransportError::Io(
                                        "lease placement was not a credit".into(),
                                    ));
                                };
                                let placed = super::transport::IssuedCreditPlacement {
                                    credit: record.credit,
                                    worker_group_id: frame.worker_group_id,
                                };
                                leased_record = Some(*record);
                                Ok((
                                    Some(placed),
                                    Box::pin(async { Ok(()) }) as super::transport::CreditSend,
                                ))
                            }
                            super::router::CreditPlacement::Deferred(_) => {
                                Err(CreditTransportError::Io(
                                    "leased credit unexpectedly deferred".into(),
                                ))
                            }
                        })
                } else {
                    self.dispatcher.issue_cursor(&request)
                };
                match issuance {
                    Ok((Some(placement), send)) => {
                        *self
                            .outcome
                            .placements
                            .entry(placement.worker_group_id)
                            .or_insert(0) += 1;
                        self.cursor_mut().on_issued(
                            &planned,
                            request.phase_credit_index,
                            placement.worker_group_id,
                        );
                        self.in_flight.insert(placement.credit, planned);
                        census.routed(
                            self.clock.now_ns(),
                            self.in_flight.len(),
                            self.outcome.settled() > terminal_baseline,
                        );
                        // A seamless successor may introduce a prefill cap, so
                        // retain predecessor charges even if its own phase was
                        // uncapped. First-token/terminal events release them.
                        if phase.graph_mode.is_none() {
                            self.awaiting_first_token
                                .insert(placement.credit, placement.worker_group_id);
                        }
                        self.outcome.issued += 1;
                        self.phase_issued += 1;
                        self.truncation_reserved_requests =
                            self.truncation_reserved_requests.saturating_sub(1);
                        self.next_dispatch_ordinal += 1;
                        issued += 1;
                        if starts_session {
                            sessions_started += 1;
                            self.sessions_with_unsent_turns += 1;
                            if let Some(remaining) = self.rate_session_roots_remaining.as_mut() {
                                *remaining = remaining.saturating_sub(1);
                            }
                        }
                        if is_final_turn {
                            self.sessions_with_unsent_turns =
                                self.sessions_with_unsent_turns.saturating_sub(1);
                        }
                        // Match the oracle's issuance-time "more credits" result:
                        // a final multi-turn session root still consumes one unused
                        // lookahead draw, even though no more roots may be issued.
                        let sending_complete =
                            phase.requests.is_some_and(|budget| issued >= budget)
                                || (phase
                                    .sessions
                                    .is_some_and(|bound| sessions_started >= bound)
                                    && self.sessions_with_unsent_turns == 0);
                        self.phase_sending_open = !sending_complete;
                        // Accept exact credit ownership before polling the send:
                        // a dequeue receipt or early Return may arrive while
                        // the local transport submission is still pending.
                        if let Some(record) = leased_record {
                            self.stage_lease_record(
                                source,
                                placement.worker_group_id,
                                record,
                                &mut pending_leases,
                                remaining,
                            )
                            .await?;
                        } else {
                            let submit_start_ns = self.clock.now_ns();
                            self.submit_servicing(source, send, remaining).await?;
                            census.submitted(submit_start_ns, self.clock.now_ns());
                        }
                        if ordinary_rate && starts_session && !sending_complete {
                            cached_root =
                                Some(self.cursor_mut().next_new_session()?.ok_or_else(|| {
                                    CreditIssuerError::Actuator(
                                        "request-rate cursor exhausted new-session lookahead"
                                            .into(),
                                    )
                                })?);
                        }
                    }
                    Ok((None, _)) => {
                        // Only a `no_request` credit defers, and this issuer
                        // never sets that flag.
                        return Err(CreditTransportError::Io(
                            "credit dispatcher deferred a credit the issuer did not mark \
                             no_request"
                                .to_owned(),
                        )
                        .into());
                    }
                    Err(CreditTransportError::Router(
                        CreditRouterError::NoDispatchableWorkerGroup,
                    )) => {
                        // This credit has no eligible group right now: every
                        // group may be draining/gone, or its explicit/sticky
                        // owner may be draining. Put the work back and wait for
                        // the topology to change rather than burning the budget
                        // on an unplaceable credit. Fail closed only when no
                        // group can carry work at all -- which excludes a group
                        // mid-replacement, whose successor is expected to
                        // announce; see [`Self::has_routable_worker_group`].
                        if ordinary_rate && planned.turn_index == 0 {
                            cached_root = Some(planned);
                        } else {
                            self.cursor_mut().return_unplaced(planned);
                        }
                        if !pending_leases.is_empty() {
                            self.flush_lease_records(source, &mut pending_leases, remaining)
                                .await?;
                            continue;
                        }
                        if !self.has_routable_worker_group() {
                            return Err(CreditIssuerError::NoWorkerGroups {
                                remaining: phase
                                    .requests
                                    .map_or(0, |budget| budget.saturating_sub(issued)),
                            });
                        }
                        self.service_one_event(source, remaining).await?;
                    }
                    Err(error) => return Err(error.into()),
                }
                continue;
            }

            // At the concurrency cap, or the budget is spent with a tail still
            // outstanding.
            if self.in_flight.is_empty() {
                break;
            }
            if owes_work && !admits && (actuators.has_slot_ramp() || actuators.adaptive.is_some()) {
                // A rising slot ramp is the *other* thing that can admit the
                // next credit here. Waiting only on an inbound event would
                // degrade a `1 -> N` ramp into one extra credit per completion.
                //
                // An adaptive phase adds two more: a decision that raises the
                // cap (same notify), and a terminal decision that ends issuance
                // outright. Both arrive from the assessment task while this
                // loop is parked against a cap that the assessment is exactly
                // what moves, so neither can be left to inbound traffic.
                let raised = actuators.admission_raised.clone();
                let scale = actuators
                    .adaptive
                    .as_ref()
                    .map(|adaptive| adaptive.scale.clone());
                let adaptive_stopped = async {
                    match &scale {
                        Some(scale) => scale.wait_until_stop_sending().await,
                        None => std::future::pending::<()>().await,
                    }
                };
                tokio::select! {
                    biased;
                    result = self.service_one_event(source, remaining) => result?,
                    () = raised.notified() => {}
                    () = adaptive_stopped => {}
                }
                continue;
            }
            // Nothing else can change admission, so only an inbound event moves
            // the run on.
            self.service_one_event(source, remaining).await?;
        }

        // A loop's WARMUP phase hands its lane frontier to PROFILING: the
        // primer credit indices and cursor advances must survive the boundary,
        // and no lane has passed its slice yet, so only the phase that owns the
        // loop's slices reports and retires it.
        if !phase.is_warmup
            && let Some(active) = self.graph_loop.take()
        {
            let lanes = active.lanes.borrow();
            let unfinished = lanes.unfinished_slices();
            if unfinished > 0 {
                let total = lanes.lane_count();
                tracing::warn!(
                    unfinished,
                    total,
                    "Loop: stopped with {unfinished} of {total} slices unfinished, so these \
                     results do not cover the whole loop."
                );
            }
        }
        self.rate_session_roots_remaining = None;
        if phase.graph_mode.is_some() && actuators.adaptive.is_some() {
            self.flush_graph_window(source, phase_index).await?;
        }
        self.adaptive_windows = None;
        let mut has_retired_credits = false;
        for credit in self.in_flight.keys() {
            if let std::collections::btree_map::Entry::Vacant(entry) =
                self.retired_credit_phases.entry(*credit)
            {
                entry.insert(phase_index);
                has_retired_credits = true;
            }
        }
        // Keep custom cursor resources alive until their own last return. Late
        // predecessor settlements retire sessions, never feed the new cursor.
        if has_retired_credits {
            if let Some(cursor) = self.phase_cursor.take() {
                self.retired_cursors.insert(phase_index, cursor);
            }
        } else {
            self.phase_cursor = None;
        }
        actuators.finish_rate_actuators().await?;
        self.finalize_adaptive(source, &actuators, phase_index)
            .await?;
        census.emit(phase_index, phase_start_ns, issued, lease_mode);
        Ok(())
    }

    /// Finish the current phase's graph loop on every worker group once every
    /// lane passed its slice, or once the phase stops owing work (its sending
    /// deadline), exactly when a single process truncates its in-flight traces.
    async fn finish_graph_loop_if_due<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        owes_work: bool,
    ) -> Result<(), CreditIssuerError> {
        let Some(active) = self.graph_loop.as_mut() else {
            return Ok(());
        };
        // A warmup phase's cursor exhausts on its own and the phase ends when
        // its primers drain, exactly as the single-process warmup does. The
        // finish would instead truncate primers still on the wire, because a
        // warmup stops owing work as soon as its last primer is issued.
        if active.is_warmup {
            return Ok(());
        }
        if active.finish_sent || (owes_work && !active.lanes.borrow().is_finished()) {
            return Ok(());
        }
        active.finish_sent = true;
        let phase = active.phase;
        self.validate_graph_authority()?;
        let sends = self.dispatcher.graph_loop_finish_cursors(phase)?;
        self.submit_graph_directives(source, sends).await
    }

    /// Whether a phase is lease-eligible: count-bounded with no duration, rate,
    /// ramp, adaptive, user-population, fixed-schedule, or graph anchor. Every
    /// other shape keeps the ordinary per-credit path — those need anchored
    /// eligibility and measured fidelity before leasing is safe.
    fn lease_eligible(phase: &IssuerPhase) -> bool {
        phase.requests.is_some()
            && phase.duration_ns.is_none()
            && phase.rate_per_sec.is_none()
            && phase.concurrency_ramp.is_none()
            && phase.prefill_ramp.is_none()
            && phase.rate_ramp.is_none()
            && phase.rate_series.is_none()
            && phase.adaptive.is_none()
            && phase.user_centric.is_none()
            && phase.fixed_schedule.is_none()
            && phase.graph_mode.is_none()
    }

    fn lease_command(
        admission: super::lease::LeasePhaseAdmission,
        lease: super::lease::LeaseId,
        records: Vec<super::protocol::CreditDispatch>,
    ) -> super::protocol::ControllerCreditCommand {
        super::protocol::ControllerCreditCommand::Grant {
            lease,
            phase: admission.phase,
            expires_in_ns: admission.expires_in_ns,
            concurrency_cap: admission.concurrency_cap,
            prefill_budget: admission.prefill_budget,
            max_retained_bytes: admission.max_retained_bytes as u64,
            records,
        }
    }

    fn lease_pack_fits(
        admission: super::lease::LeasePhaseAdmission,
        records: &[super::protocol::CreditDispatch],
    ) -> bool {
        if records.is_empty() || records.len() > admission.max_grant_items {
            return false;
        }
        let probe = Self::lease_command(
            admission,
            super::lease::LeaseId {
                epoch: admission.epoch,
                member: 0,
                ordinal: 0,
            },
            records.to_vec(),
        );
        crate::distributed::credit::protocol::eager::split_controller_command(
            &probe,
            admission.eager_budget,
        )
        .is_ok()
    }

    /// Stage only records the canonical loop already reserved globally. A full
    /// inventory falls back to ordinary dispatch rather than imposing a new
    /// request-concurrency limit from transport storage. Pending older records
    /// always escape first, preserving the member's seeded order.
    async fn stage_lease_record<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        member: u32,
        record: super::protocol::CreditDispatch,
        pending: &mut BTreeMap<u32, Vec<super::protocol::CreditDispatch>>,
        remaining: u64,
    ) -> Result<(), CreditIssuerError> {
        let admission = *self.lease_admissions.get(&member).ok_or_else(|| {
            CreditIssuerError::Actuator("lease member lacks independent admission".into())
        })?;
        let mut candidate = pending.get(&member).cloned().unwrap_or_default();
        candidate.push(record.clone());
        if !Self::lease_pack_fits(admission, &candidate) {
            self.flush_member_lease(source, member, pending, remaining)
                .await?;
            candidate = vec![record.clone()];
        }
        let (live_items, live_bytes) = self
            .lease_entries
            .values()
            .filter(|(owner, _)| *owner == member)
            .fold((0usize, 0usize), |(items, bytes), (_, charge)| {
                (items + 1, bytes.saturating_add(*charge))
            });
        let pending_bytes = candidate.iter().try_fold(0usize, |total, record| {
            total.checked_add(super::lease::retained_entry_bytes(record))
        });
        let fits_inventory = live_items
            .checked_add(candidate.len())
            .is_some_and(|count| count <= admission.max_retained_items)
            && pending_bytes
                .and_then(|bytes| live_bytes.checked_add(bytes))
                .is_some_and(|bytes| bytes <= admission.max_retained_bytes);
        if !self.lease_ordinary_members.contains(&member)
            && fits_inventory
            && Self::lease_pack_fits(admission, &candidate)
        {
            pending.insert(member, candidate);
            return Ok(());
        }
        self.flush_member_lease(source, member, pending, remaining)
            .await?;
        self.lease_ordinary_members.insert(member);
        let routed = super::protocol::RoutedCreditCommand::new(
            member,
            super::protocol::ControllerCreditCommand::Credit(Box::new(record)),
        );
        let send = self.dispatcher.sink_mut().send_cursor(routed);
        self.submit_servicing(source, send, remaining).await
    }

    async fn flush_member_lease<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        member: u32,
        pending: &mut BTreeMap<u32, Vec<super::protocol::CreditDispatch>>,
        remaining: u64,
    ) -> Result<(), CreditIssuerError> {
        let Some(records) = pending.remove(&member) else {
            return Ok(());
        };
        let admission = *self.lease_admissions.get(&member).ok_or_else(|| {
            CreditIssuerError::Actuator("lease member admission disappeared".into())
        })?;
        if !Self::lease_pack_fits(admission, &records) {
            return Err(CreditIssuerError::Actuator(
                "lease pack exceeds admitted eager/item limits".into(),
            ));
        }
        if self.lease_ledger.epoch() != admission.epoch {
            return Err(CreditIssuerError::Actuator(
                "lease epoch differs from active admission".into(),
            ));
        }
        let ids = records
            .iter()
            .map(|record| record.credit)
            .collect::<Vec<_>>();
        let lease = self
            .lease_ledger
            .grant(member, None, ids.clone())
            .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?;
        let now = aiperf_workloads::routing::ids::Tick(self.clock.now_ns().max(0) as u64);
        for credit in ids {
            self.lease_ledger
                .start(lease, credit, now)
                .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?;
        }
        for record in &records {
            self.lease_entries.insert(
                record.credit,
                (member, super::lease::retained_entry_bytes(record)),
            );
        }
        let routed = super::protocol::RoutedCreditCommand::new(
            member,
            Self::lease_command(admission, lease, records),
        );
        let send = self.dispatcher.sink_mut().send_cursor(routed);
        self.submit_servicing(source, send, remaining).await
    }

    async fn flush_lease_records<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        pending: &mut BTreeMap<u32, Vec<super::protocol::CreditDispatch>>,
        remaining: u64,
    ) -> Result<(), CreditIssuerError> {
        while let Some(member) = pending.keys().next().copied() {
            self.flush_member_lease(source, member, pending, remaining)
                .await?;
        }
        Ok(())
    }

    /// Close out this phase's adaptive controller, mirroring what the local
    /// path's `AdaptiveScheduledPhaseController::stop` does at a phase boundary.
    ///
    /// The final assessment matters: a phase whose duration expires mid-window
    /// has real completions the periodic loop never got to, and without this
    /// they would be discarded and the terminal summary would report a boundary
    /// one window staler than what the run actually measured.
    ///
    /// Called only on the loop's success path. A phase that failed is not
    /// finalized: writing an `adaptive_complete` summary for a run that is about
    /// to be reported as failed would be a false record of a successful
    /// boundary discovery.
    async fn finalize_adaptive<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        actuators: &PhaseActuators,
        phase_index: u32,
    ) -> Result<(), CreditIssuerError> {
        let Some(adaptive) = actuators.adaptive.as_ref() else {
            return Ok(());
        };
        if adaptive.folded_samples.get() == 0 {
            tracing::warn!(
                component = "distributed_credit",
                phase_index,
                "this phase's adaptive controller never folded a single sample from any worker \
                 group; its control variable stayed pinned at the authored minimum for the whole \
                 phase, and the run will still report success -- check whether every worker \
                 group actually shipped an adaptive window report"
            );
        }
        adaptive.assessment.abort();
        adaptive.scale.deactivate();
        let mut failures = Vec::new();
        if !adaptive.scale.is_complete()
            && let Err(error) = adaptive.scale.assess_once()
        {
            failures.push(format!("final adaptive assessment: {error}"));
            if let Err(error) = adaptive.scale.fail_assessment(&error.to_string()) {
                failures.push(format!("failing final adaptive assessment: {error}"));
            }
        }
        if adaptive.sustain_requested.replace(false)
            && let Err(error) = self.broadcast_adaptive_sustain(source, phase_index).await
        {
            failures.push(format!("final adaptive sustain service: {error}"));
        }
        if let Err(error) = adaptive.scale.complete_phase() {
            failures.push(format!("completing adaptive phase: {error}"));
        }
        if let Some(error) = adaptive.scale.last_error() {
            failures.push(format!("adaptive assessment failed: {error}"));
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(CreditIssuerError::Actuator(failures.join("; ")))
        }
    }

    /// Tell every registered worker group to stop counting requests that were
    /// already in flight, because this phase's adaptive controller entered
    /// `sustain`.
    ///
    /// Per-peer send failures are best effort: a missed cutoff contaminates the
    /// group's first sustain window and is logged. Protocol or stream failures
    /// while servicing the send are fatal; a delivery warning cannot weaken the
    /// issuer's authenticated event boundary.
    async fn broadcast_adaptive_sustain<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        phase: u32,
    ) -> Result<(), CreditIssuerError> {
        if self.graph_run {
            self.validate_graph_authority()?;
            let sends = self.dispatcher.adaptive_sustain_cursors(phase)?;
            let sends = sends.into_iter().map(|(worker_group_id, send)| {
                let send: super::transport::CreditSend = Box::pin(async move {
                    if let Err(error) = send.await {
                        tracing::warn!(component = "distributed_credit", worker_group_id, phase, %error,
                            "adaptive sustain cutoff was not delivered; this group's first sustain window may include requests that started before the boundary");
                    }
                    Ok(())
                });
                (worker_group_id, send)
            }).collect();
            return self.submit_graph_directives(source, sends).await;
        }
        let sends = self.dispatcher.adaptive_sustain_cursors(phase)?;
        self.queue_ordinary_controls(sends, phase, "adaptive sustain cutoff");
        self.service_ordinary_controls(source).await
    }

    fn rate_session_plan_sent(&self) -> bool {
        self.rate_session_roots_remaining == Some(0) && self.sessions_with_unsent_turns == 0
    }

    async fn pace_rate_until<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        mut fire_ns: i64,
        deadline_ns: Option<i64>,
        pacer: &mut PhasePacer,
        rate_changes: &mut Option<tokio::sync::watch::Receiver<()>>,
    ) -> Result<i64, CreditIssuerError> {
        loop {
            let wake_ns = deadline_ns.map_or(fire_ns, |deadline| fire_ns.min(deadline));
            tokio::select! {
                biased;
                changed = async {
                    match rate_changes.as_mut() {
                        Some(changes) => changes.changed().await,
                        None => std::future::pending().await,
                    }
                } => {
                    changed.map_err(|_| CreditIssuerError::Actuator(
                        "controller rate-change signal closed while pacing".to_owned(),
                    ))?;
                    if deadline_ns.is_some_and(|deadline| self.clock.now_ns() >= deadline) {
                        return Ok(fire_ns);
                    }
                    if let Some(intervals) = pacer.intervals() {
                        fire_ns = fire_ns.min(self.clock.now_ns().saturating_add(
                            intervals.borrow_mut().next_interval_ns(),
                        ));
                    }
                }
                result = self.pace_until(source, wake_ns) => {
                    result?;
                    return Ok(fire_ns);
                }
            }
        }
    }

    /// Wait until `fire_ns`, applying inbound events rather than ignoring them.
    ///
    /// Servicing events while paced is what keeps the concurrency ledger honest
    /// at low rates: a run that sleeps blind between arrivals would see every
    /// return arrive in one burst at the next issue instead of releasing slots
    /// as it goes.
    ///
    /// The liveness sweep is not suspended by pacing: a low-rate phase can park
    /// here longer than the sweep interval, so the pace sleep is capped at the
    /// sweep's absolute deadline and a due sweep runs before the pace
    /// continues. The sleep arm loops rather than returns because it can now
    /// fire for the sweep deadline as well as the pacing target; the top of
    /// the loop re-reads both.
    async fn pace_until<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        fire_ns: i64,
    ) -> Result<(), CreditIssuerError> {
        loop {
            if let Some(policy) = self.liveness {
                self.sweep_if_due(source, policy)?;
            }
            let remaining = fire_ns.saturating_sub(self.clock.now_ns());
            if remaining <= 0 || self.rate_session_plan_sent() {
                return Ok(());
            }
            // Pace to the absolute target so descriptor checkout and reactor
            // registration are not added to the wake. A liveness sweep is an
            // absolute ceiling on that target, not a duration.
            let target_ns = if self.liveness.is_some() {
                // sweep_if_due installs the sweep schedule whenever liveness
                // is set; without one, the fire time is the only target.
                self.next_sweep_at_ns
                    .map_or(fire_ns, |sweep_ns| fire_ns.min(sweep_ns))
            } else {
                fire_ns
            };
            let sleep = self.clock.clone().sleep_until(target_ns);
            tokio::select! {
                biased;
                frame = source.recv() => match frame? {
                    Some(frame) => self.apply_event(&frame)?,
                    // The lane is gone. Stop pacing and let the issue trial
                    // that follows report the closure with full context.
                    None => return Ok(()),
                },
                () = sleep => {}
            }
        }
    }

    /// Reconcile one finite source-owned frontier without yielding or chasing
    /// later arrivals. A final absence fence immediately following this call is
    /// the local linearization: a later announcement sees that permanent fence.
    fn drain_ready_credit_events<E: CreditEventSource>(
        &mut self,
        source: &mut E,
    ) -> Result<(), CreditIssuerError> {
        for frame in source.take_ready_snapshot() {
            self.apply_event(&frame?)?;
        }
        Ok(())
    }

    fn queue_ordinary_controls(
        &mut self,
        sends: BTreeMap<u32, super::transport::CreditSend>,
        phase: u32,
        purpose: &'static str,
    ) {
        for (group, send) in sends {
            self.ordinary_controls
                .entry(group)
                .or_default()
                .push_back(OrdinaryControl {
                    phase,
                    purpose,
                    send,
                });
        }
    }

    /// Poll every identity independently, but never bypass that identity's
    /// original FIFO head. Absent recoverable peers remain owned and pollable:
    /// genuine late completions/errors are observed, not reconstructed.
    fn poll_ordinary_controls(&mut self, cx: &mut std::task::Context<'_>) {
        for (worker_group_id, queue) in &mut self.ordinary_controls {
            while let Some(control) = queue.front_mut() {
                let std::task::Poll::Ready(result) = control.send.as_mut().poll(cx) else {
                    break;
                };
                if let Err(error) = result {
                    self.has_control_failure = true;
                    tracing::warn!(component = "distributed_credit", worker_group_id,
                        phase = control.phase, purpose = control.purpose, %error,
                        "ordinary control was not delivered; phase progress or sustain measurements may be incomplete");
                }
                queue.pop_front();
            }
        }
        self.ordinary_controls.retain(|_, queue| !queue.is_empty());
    }

    async fn service_ordinary_controls<E: CreditEventSource>(
        &mut self,
        source: &mut E,
    ) -> Result<(), CreditIssuerError> {
        loop {
            let parked = std::future::poll_fn(|cx| {
                std::task::Poll::Ready(self.poll_ordinary_controls_parked(cx).is_ready())
            })
            .await;
            if parked {
                self.drain_ready_credit_events(source)?;
                if !self
                    .ordinary_controls
                    .keys()
                    .any(|group| self.dispatcher.router().is_registered(*group))
                {
                    return Ok(());
                }
            }
            self.service_one_event_or_controls(source, 0, true).await?;
        }
    }

    fn poll_ordinary_controls_parked(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<()> {
        self.poll_ordinary_controls(cx);
        if self
            .ordinary_controls
            .keys()
            .any(|group| self.dispatcher.router().is_registered(*group))
        {
            std::task::Poll::Pending
        } else {
            std::task::Poll::Ready(())
        }
    }

    /// Transfer replay requests to their retained original FIFO before any
    /// await. Draining this barrier before routing prevents a returning peer
    /// from receiving a later phase's credit ahead of its missing boundaries.
    async fn replay_missed_phase_boundaries<E: CreditEventSource>(
        &mut self,
        source: &mut E,
    ) -> Result<(), CreditIssuerError> {
        loop {
            self.drain_ready_credit_events(source)?;
            while let Some(&worker_group_id) = self.pending_boundary_replays.front() {
                let fired = self.phase_boundaries_fired;
                let sends = self
                    .dispatcher
                    .phase_boundary_replay_cursors(worker_group_id, fired)?;
                if !sends.is_empty() {
                    tracing::info!(
                        component = "distributed_credit",
                        worker_group_id,
                        phases_completed = fired,
                        "replaying missed phase boundaries to the re-admitted successor"
                    );
                }
                let queue = self.ordinary_controls.entry(worker_group_id).or_default();
                for (phase, send) in sends.into_iter().enumerate() {
                    queue.push_back(OrdinaryControl {
                        phase: phase as u32,
                        purpose: "phase boundary replay",
                        send,
                    });
                }
                // No await separates transfer to the retained FIFO from removal
                // of the replay request. Cancellation can neither lose it nor
                // manufacture a replacement cursor for an ambiguous submission.
                self.pending_boundary_replays.pop_front();
            }
            self.service_ordinary_controls(source).await?;
            if self.pending_boundary_replays.is_empty() {
                return Ok(());
            }
        }
    }

    /// Echo every queued round-trip probe back to the worker group that sent it.
    ///
    /// **Best-effort, non-blocking and per peer.** A sink over a bounded local
    /// lane applies real backpressure once that lane fills
    /// (`CreditCommandSink::send`), and [`Self::service_one_event`] is called
    /// directly from several issuer loops — not only from cancellable
    /// `submit_servicing` arms — so awaiting a wedged peer here would stall
    /// event servicing and the liveness sweep for every other worker group.
    ///
    /// Each peer's unfinished submission is kept in
    /// [`Self::pending_time_pong_sends`] and polled once per pass. Keeping one
    /// slot per peer, rather than one for the whole issuer, is what stops a
    /// group whose lane stays full from starving every other group's echo: a
    /// single slot would be resumed and returned on every pass before the others
    /// were reached.
    ///
    /// A probe echo is the one thing on this lane that may be dropped without
    /// loss: the worker's probe times out and retries, and the previous baseline
    /// stands.
    fn drain_time_pongs(&mut self) {
        // Advance every peer's in-flight submission.
        let in_flight: Vec<u32> = self.pending_time_pong_sends.keys().copied().collect();
        for worker_group_id in in_flight {
            let result = match self.pending_time_pong_sends.get_mut(&worker_group_id) {
                Some((_, _, send)) => poll_send_once(send),
                None => continue,
            };
            let Some((sequence, sent_at_ns, send)) =
                self.pending_time_pong_sends.remove(&worker_group_id)
            else {
                continue;
            };
            match result {
                std::task::Poll::Ready(result) => {
                    self.finish_time_pong(worker_group_id, sequence, sent_at_ns, result);
                }
                std::task::Poll::Pending => {
                    // The peer's lane is still full. Put the submission back and
                    // let the issuer keep servicing events; the next pass
                    // resumes it.
                    self.pending_time_pong_sends
                        .insert(worker_group_id, (sequence, sent_at_ns, send));
                }
            }
        }
        // Start one submission for every peer that has a queued echo and none in
        // flight.
        let queued: Vec<(u32, u64, i64)> = self.pending_time_pongs.iter().copied().collect();
        for (worker_group_id, sequence, sent_at_ns) in queued {
            if self.pending_time_pong_sends.contains_key(&worker_group_id) {
                continue;
            }
            let mut send = self
                .dispatcher
                .send_time_pong(worker_group_id, sequence, sent_at_ns);
            match poll_send_once(&mut send) {
                std::task::Poll::Ready(result) => {
                    self.finish_time_pong(worker_group_id, sequence, sent_at_ns, result);
                }
                std::task::Poll::Pending => {
                    self.pending_time_pong_sends
                        .insert(worker_group_id, (sequence, sent_at_ns, send));
                }
            }
        }
    }

    /// Retire the queue entry one completed echo carried.
    ///
    /// Removes exactly that entry rather than the queue's front: a newer ping
    /// from the same group may have superseded it while the send was in flight,
    /// and that newer entry must stay queued.
    fn finish_time_pong(
        &mut self,
        worker_group_id: u32,
        sequence: u64,
        sent_at_ns: i64,
        result: Result<(), super::transport::CreditTransportError>,
    ) {
        if let Some(position) = self
            .pending_time_pongs
            .iter()
            .position(|entry| *entry == (worker_group_id, sequence, sent_at_ns))
        {
            self.pending_time_pongs.remove(position);
        }
        if let Err(error) = result {
            self.has_control_failure = true;
            tracing::debug!(
                component = "distributed_credit",
                worker_group_id,
                sequence,
                %error,
                "round-trip probe echo was not delivered; the worker's probe will time \
                 out and retry"
            );
        }
    }

    async fn submit_servicing<E: CreditEventSource, T>(
        &mut self,
        source: &mut E,
        mut send: super::transport::CreditFuture<T>,
        remaining: u64,
    ) -> Result<T, CreditIssuerError> {
        loop {
            tokio::select! {
                biased;
                result = &mut send => return result.map_err(Into::into),
                result = self.service_one_event(source, remaining) => result?,
            }
        }
    }

    /// Apply exactly one inbound event, or one liveness sweep.
    ///
    /// `remaining` is the caller's own view of the phase budget still owed
    /// (`0` for an unbounded phase or one whose budget is already spent) --
    /// this method has no `IssuerPhase` of its own, so a caller that wants an
    /// accurate [`CreditIssuerError::LaneClosed::remaining`] must compute it
    /// before calling.
    ///
    /// The sweep is periodic, not idle-gated: its next deadline is anchored on
    /// the injected clock and arriving traffic never resets it, so a lane kept
    /// busy by a surviving worker group cannot starve it. A sweep already past
    /// its deadline runs before one more event is serviced; otherwise the wait
    /// is capped at the deadline so a parked lane still sweeps on cadence.
    async fn service_one_event<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        remaining: u64,
    ) -> Result<(), CreditIssuerError> {
        self.service_one_event_or_controls(source, remaining, false)
            .await
    }

    /// Keep the receive and clock sleep pinned across Pending while ordinary
    /// cursors progress. Recreating this wait on every poll drops/disarms its
    /// timer; storing only an absolute deadline does not retain a wake source.
    async fn service_one_event_or_controls<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        remaining: u64,
        poll_controls: bool,
    ) -> Result<(), CreditIssuerError> {
        // A parked lane wakes on the sweep cadence even with no inbound
        // traffic; replacements published while silent still settle then
        // rather than waiting out the whole liveness timeout.
        self.settle_replaced_incarnations()?;
        // Round-trip probe echoes are advanced before this call parks on the
        // lane, so a worker's probe does not wait behind the next inbound frame.
        // The drain never awaits: a full peer lane leaves the submission queued
        // for the next pass rather than stalling this loop.
        self.drain_time_pongs();
        // NOTE: no boundary-replay drain here — this method also runs as a
        // `submit_servicing` select arm, where a completed outer send cancels
        // the arm mid-drain. Replays drain only from non-cancellable points:
        // the `run_phase` issue loop (top and pre-issuance) and
        // `complete_phase` before the broadcast.
        let Some(policy) = self.liveness else {
            return tokio::select! {
                biased;
                () = std::future::poll_fn(|cx| self.poll_ordinary_controls_parked(cx)), if poll_controls => Ok(()),
                frame = source.recv() => match frame? {
                    Some(frame) => self.apply_event(&frame),
                    None => Err(CreditIssuerError::LaneClosed {
                        outstanding: self.in_flight.len(),
                        remaining,
                    }),
                },
            };
        };
        if self.sweep_if_due(source, policy)? {
            return Ok(());
        }
        #[expect(
            clippy::expect_used,
            reason = "invariant: sweep_if_due installs the sweep schedule whenever liveness is set"
        )]
        let until_next_sweep_ns = self
            .next_sweep_at_ns
            .expect("sweep_if_due installs the sweep schedule when liveness is set")
            .saturating_sub(self.clock.now_ns());
        let sleep = self.clock.clone().sleep(until_next_sweep_ns);
        tokio::select! {
            biased;
            () = std::future::poll_fn(|cx| self.poll_ordinary_controls_parked(cx)), if poll_controls => Ok(()),
            frame = source.recv() => match frame? {
                Some(frame) => self.apply_event(&frame),
                None => Err(CreditIssuerError::LaneClosed {
                    outstanding: self.in_flight.len(),
                    remaining,
                }),
            },
            () = sleep => {
                self.sweep_if_due(source, policy)?;
                Ok(())
            }
        }
    }

    /// Run one liveness sweep if its periodic deadline has passed on the
    /// injected clock, then advance the schedule by one interval. Returns
    /// whether a sweep ran.
    ///
    /// This is the periodic cadence the oracle's sweep task runs on -- a
    /// free-running `@background_task(interval=STALE_TIME)`, independent of
    /// inbound traffic (pinned aiperf @ 62510dc2b, started as an independent
    /// task at service start). The
    /// schedule advances from the post-sweep `now`, not from the deadline it
    /// fired against, so a stalled loop resumes on a fresh interval instead of
    /// storming catch-up sweeps -- the same drift shape as the oracle's
    /// sleep-between-runs loop, and the router's own delayed-sweep guard
    /// remains the forgiveness path for a genuinely stalled loop.
    fn sweep_if_due<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        policy: LivenessPolicy,
    ) -> Result<bool, CreditIssuerError> {
        let now_ns = self.clock.now_ns();
        let next_sweep_at_ns = *self
            .next_sweep_at_ns
            .get_or_insert_with(|| now_ns.saturating_add(policy.sweep_interval_ns));
        if now_ns < next_sweep_at_ns {
            return Ok(false);
        }
        // Admission can publish a replacement before its successor queues any
        // frame. Settle that handoff even for an empty ingress snapshot, so a
        // stale predecessor cannot terminally fence its admitted successor.
        // Lease reservations retain settle_replaced_incarnations' conservatism.
        self.settle_replaced_incarnations()?;
        // Every due-sweep caller, including pacing and ready-send issue loops,
        // reconciles one finite ingress frontier before confirmation can fence
        // an identity. No await separates the snapshot from that decision, and
        // neither queued traffic nor successful issuance resets the cadence.
        self.drain_ready_credit_events(source)?;
        self.sweep_stale_worker_groups(policy)?;
        self.next_sweep_at_ns = Some(self.clock.now_ns().saturating_add(policy.sweep_interval_ns));
        Ok(true)
    }

    /// Add one worker group's reported window slice to the phase's open
    /// assessment window.
    ///
    /// Concatenation and addition, nothing else: the merge of N worker groups'
    /// slices into the one window the controller assesses is exact, because
    /// every group measured disjoint requests and the controller's own period
    /// supplies the boundary (see `ControllerWindowSampler`). A report for a
    /// phase other than the one running is dropped — that is a report that
    /// crossed a phase boundary in flight, and folding it would attribute one
    /// phase's measurements to another's control decision.
    fn fold_adaptive_window(
        &mut self,
        report: &super::protocol::AdaptiveWindowReport,
    ) -> Result<(), CreditIssuerError> {
        let Some((phase, inbox, folded_samples)) = self.adaptive_windows.as_ref() else {
            return Ok(());
        };
        if *phase != report.phase {
            tracing::debug!(
                component = "distributed_credit",
                reported_phase = report.phase,
                active_phase = *phase,
                worker = %report.worker,
                "discarding an adaptive window report from another phase"
            );
            return Ok(());
        }
        let mut inbox = inbox.borrow_mut();
        let room = MAX_ADAPTIVE_WINDOW_INBOX_SAMPLES.saturating_sub(inbox.completed.len());
        if room < report.successful_requests.len() {
            return Err(CreditIssuerError::Actuator(format!(
                "adaptive_window_sample_capacity_exceeded: phase={} accumulated={} reported={} limit={MAX_ADAPTIVE_WINDOW_INBOX_SAMPLES}; assessment resource bound exceeded, no samples discarded from a successful run",
                report.phase,
                inbox.completed.len(),
                report.successful_requests.len(),
            )));
        }
        let accepted = report.successful_requests.len();
        inbox.completed.reserve(accepted);
        inbox.completed.extend(
            report
                .successful_requests
                .iter()
                .map(|sample| RequestSample {
                    request_latency_ns: sample.request_latency_ns,
                    ttft_ns: sample.ttft_ns,
                    inter_token_latency_ns: sample.inter_token_latency_ns,
                    output_sequence_length: sample
                        .output_sequence_length
                        .map(|value| value as usize),
                }),
        );
        inbox.errors = inbox.errors.saturating_add(report.errors as usize);
        inbox.cancelled = inbox.cancelled.saturating_add(report.cancelled as usize);
        let total = accepted as u64 + report.errors as u64 + report.cancelled as u64;
        folded_samples.set(folded_samples.get().saturating_add(total));
        Ok(())
    }

    /// Run one periodic liveness sweep and reclaim what any confirmed-silent
    /// worker group held.
    ///
    /// The sweep's own guards decide whether anything is evicted: a group
    /// must be past the cutoff on two consecutive sweeps, a sweep arriving
    /// far later than `policy.sweep_interval_ns` is treated as evidence that
    /// *this* loop stalled rather than that every group died, and no sweep
    /// evicts during teardown.
    ///
    /// # The sweep's cadence is a real periodic timer, and the delayed-sweep
    /// guard is calibrated against exactly that cadence
    ///
    /// The sweep is scheduled from an absolute injected-clock deadline
    /// ([`Self::sweep_if_due`]) that arriving traffic never resets: a lane kept
    /// busy by a surviving worker group sweeps on the same
    /// `sweep_interval_ns` cadence as an idle one, matching the oracle's
    /// free-running `@background_task(interval=STALE_TIME)` sweep (pinned
    /// aiperf @ 62510dc2b). The
    /// observed gap between sweeps therefore stays within one interval plus
    /// one in-flight event service, and a gap past the guard's
    /// `max_sweep_gap_ticks` (4x nominal) means what the guard exists to
    /// detect: *this* loop stalled. Eviction latency for a dead group is
    /// pinned to `policy.timeout_ns` (plus up to two intervals for the
    /// two-strike confirmation) regardless of lane load.
    fn sweep_stale_worker_groups(
        &mut self,
        policy: LivenessPolicy,
    ) -> Result<(), CreditIssuerError> {
        if self.lease_ledger.conservation().live != 0 {
            let now_ns = self.clock.now_ns();
            let previous = self.lease_last_sweep_ns.replace(now_ns);
            // Match the ordinary router's 4x delayed-loop forgiveness. Local
            // preemption is not repeated evidence of remote silence.
            if previous.is_some_and(|last| {
                now_ns.saturating_sub(last) > policy.sweep_interval_ns.saturating_mul(4)
            }) {
                self.lease_suspects.clear();
                return Ok(());
            }
            let candidates = self
                .dispatcher
                .router()
                .stale_worker_group_candidates(policy.timeout_ns);
            let suspects = candidates
                .into_iter()
                .filter(|member| {
                    self.lease_entries
                        .values()
                        .any(|(owner, _)| owner == member)
                })
                .collect::<std::collections::BTreeSet<_>>();
            if let Some(member) = suspects.intersection(&self.lease_suspects).next().copied() {
                // A failed run is not a death certificate. Keep every router
                // reservation, cursor entry, prefill slot and lease charge.
                return Err(CreditIssuerError::UnresolvedLeaseAuthority {
                    worker_group_id: member,
                    live: self.lease_ledger.conservation().live,
                });
            }
            self.lease_suspects = suspects;
            return Ok(());
        }
        self.lease_suspects.clear();
        self.lease_last_sweep_ns = None;
        let sweep_interval_ns = policy.sweep_interval_ns.max(0) as u64;
        let outcome = self
            .dispatcher
            .router_mut()
            .sweep_stale_worker_groups(policy.timeout_ns, sweep_interval_ns);
        let timeout_ns = policy.timeout_ns;
        if let Some(skipped) = outcome.skipped {
            tracing::debug!(
                component = "distributed_credit",
                reason = ?skipped,
                "skipping a worker-group liveness sweep"
            );
            return Ok(());
        }
        for worker in &outcome.suspected {
            tracing::debug!(
                component = "distributed_credit",
                %worker,
                "worker group is past the liveness cutoff; awaiting a second \
                 consecutive sweep before evicting it"
            );
        }
        for report in outcome.evicted {
            tracing::warn!(
                component = "distributed_credit",
                worker = %report.worker,
                reclaimed = report.terminal_returns.len(),
                timeout_secs = timeout_ns / 1_000_000_000,
                "evicting a worker group that stopped proving liveness on its credit lane \
                 for longer than the configured liveness timeout; healthy groups retain \
                 run-lifetime health reports through phase and sidecar finalization"
            );
            if let Some(worker_group_id) =
                super::router::ControllerCreditRouter::worker_group_of(&report.worker)
            {
                if let Some(control) = self.graph_control.as_mut() {
                    control
                        .evict(worker_group_id)
                        .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?;
                }
                // Ordinary routing treats only lost credits or sticky sessions
                // as anomalous; graph evictions are always terminal for
                // reconnection because their setup cannot be replayed. "Idle"
                // must also mean the group never executed. The
                // controller refuses idle excusal for a group with lifetime
                // placements (`apply_idle_eviction` rejects `placed != 0`):
                // its completed measurements are still owed, so classifying it
                // as idle would leave collection waiting on a terminal
                // partition that can never ship until `collect_timeout`.
                // Route it to the terminal list instead, where the consumer
                // records the liveness eviction and releases the barriers.
                let placed = self
                    .outcome
                    .placements
                    .get(&worker_group_id)
                    .copied()
                    .unwrap_or(0);
                let is_idle =
                    !report.anomalous && placed == 0 && self.warmup_metrics_cohort.is_none();
                if is_idle {
                    self.outcome
                        .idle_evicted_worker_groups
                        .push(worker_group_id);
                } else {
                    self.outcome.evicted_worker_groups.push(worker_group_id);
                }
                if !is_idle || self.graph_control.is_some() {
                    // Collection/phaser exclusion is absorbing. An ordinary
                    // unused idle member can still rejoin, so do not publish it
                    // until the issuer finishes with that identity still absent.
                    // Every immediately published identity is permanently fenced.
                    self.publish_terminal_measurement_loss(worker_group_id, placed, is_idle)?;
                }
            }
            for terminal in &report.terminal_returns {
                self.settle(terminal.credit, terminal.kind)?;
            }
        }
        Ok(())
    }

    /// Excuse from the collection barriers every replaced group whose admitted
    /// successor never re-announced on the credit lane. Called from
    /// [`Self::shutdown`], the latest point before the run's outcome is
    /// yielded — the controller applies these replacement-specific excusal
    /// lists only when the issuer completes. Ordinary liveness evictions are
    /// already published immediately through the notification channel.
    ///
    /// The replacement drain deregisters the group's routing identity, and an
    /// unregistered group is invisible to both the router's liveness sweep
    /// (only registered workers are staleness candidates) and
    /// [`Self::shutdown`]'s retirement loop — without this, a successor that
    /// re-admitted and then died before announcing would hold the collection
    /// barriers until the whole-run collect deadline, hours after its death
    /// was already known. A successor that HAS re-announced is registered
    /// again and back under the ordinary sweep and retirement paths, so its
    /// entry is dropped the moment that announcement registers it
    /// ([`Self::apply_event`]'s `Registered` arm) rather than left to misfire
    /// against a later, unrelated deregistration -- this pass only ever sees
    /// the groups that never re-announced. The excusal is the sweep's own
    /// recording rule (terminal unless the group never executed), and a group
    /// already excused is never recorded twice — the controller's
    /// first-cause-stands dedup is the backstop, not the mechanism.
    fn excuse_vanished_successors(&mut self) {
        let vanished: Vec<u32> = self
            .replaced_awaiting_successor
            .keys()
            .filter(|group| !self.dispatcher.router().is_registered(**group))
            .copied()
            .collect();
        for worker_group_id in vanished {
            self.replaced_awaiting_successor.remove(&worker_group_id);
            if self
                .outcome
                .evicted_worker_groups
                .contains(&worker_group_id)
                || self
                    .outcome
                    .idle_evicted_worker_groups
                    .contains(&worker_group_id)
            {
                continue;
            }
            let placed = self
                .outcome
                .placements
                .get(&worker_group_id)
                .copied()
                .unwrap_or(0);
            tracing::warn!(
                component = "distributed_credit",
                worker_group_id,
                "a replaced worker group's admitted successor never announced on the \
                 credit lane; excusing the group from collection"
            );
            if placed != 0 {
                self.outcome.evicted_worker_groups.push(worker_group_id);
            } else {
                self.outcome
                    .idle_evicted_worker_groups
                    .push(worker_group_id);
            }
        }
    }

    /// Fail every credit a fenced-out predecessor incarnation still held, for
    /// each replacement admission has published since the last drain.
    ///
    /// This is the credit-lane half of the re-admission recovery contract: admission fences the
    /// displaced
    /// incarnation's transport instance permanently at `prepare_replacement`,
    /// so every credit it still holds is uncompletable from that instant —
    /// the fenced process's frames no longer pass instance attribution. The
    /// router cannot learn any of this from the lane itself: the successor
    /// re-announces the SAME routing identity, `worker_ready` reports it as
    /// `AlreadyRegistered`, and its heartbeats keep the group provably live,
    /// so neither the two-strike liveness sweep nor an explicit retirement
    /// ever reclaims the predecessor's credits — a phase holding them never
    /// drains and the run hangs in `profiling` forever (the permanent failure
    /// the Kubernetes chaos suite reproduces on every worker-pod kill). The
    /// centralized-routing record's fail-fast contract
    /// settles each
    /// held credit with a terminal [`CreditReturnKind::WorkerLoss`] here
    /// instead, visible in the run's output rather than absorbed into it.
    ///
    /// Drained on the event lane, not on a separate notification: the publish
    /// at fencing strictly precedes the successor's admission reply, so the
    /// successor's re-announcement — and any other inbound frame — observes
    /// it at the top of [`Self::apply_event`], and a wholly silent lane still
    /// drains on the sweep cadence through [`Self::service_one_event`].
    ///
    /// A drained group is NOT pushed to the outcome's evicted lists here: its
    /// admitted successor owes this run's collection barrier its partition.
    /// The drain deregisters the routing identity, though, and an
    /// unregistered group is invisible to the router's liveness sweep — so a
    /// deregistering drain is recorded in `replaced_awaiting_successor`, and
    /// [`Self::shutdown`] excuses the group from the collection barriers if
    /// the successor never announced.
    fn settle_replaced_incarnations(&mut self) -> Result<(), CreditIssuerError> {
        let Some(replaced) = self.replaced_incarnations.as_ref() else {
            return Ok(());
        };
        for worker_group_id in replaced.drain() {
            // The liveness sweep's lease conservatism, mirrored: a failed run
            // is not a death certificate for leased credits, whose authority
            // is the fenced attestation protocol — reclaiming them here would
            // bypass it. The lease sweep's own stale-authority escalation
            // remains the answer for a replaced group holding a live lease.
            if self
                .lease_entries
                .values()
                .any(|(owner, _)| *owner == worker_group_id)
            {
                tracing::warn!(
                    component = "distributed_credit",
                    worker_group_id,
                    "a replaced worker group incarnation holds leased credits; leaving \
                     them to the lease authority rather than reclaiming them here"
                );
                continue;
            }
            let was_registered = self.dispatcher.router().is_registered(worker_group_id);
            let report = self
                .dispatcher
                .router_mut()
                .replace_worker_group_incarnation(worker_group_id)
                .map_err(CreditTransportError::from)?;
            if was_registered {
                // The identity is deregistered until the successor announces;
                // if none ever does, the liveness sweep (or shutdown) excuses
                // the group from the collection barriers on this baseline.
                self.replaced_awaiting_successor
                    .insert(worker_group_id, self.clock.now_ns());
            }
            if report.terminal_returns.is_empty() && report.evicted_sticky_roots.is_empty() {
                // The fenced predecessor held nothing (it idled, or its
                // credits were already reclaimed by a sweep that raced the
                // replacement) — nothing to settle.
                continue;
            }
            tracing::warn!(
                component = "distributed_credit",
                worker_group_id,
                reclaimed = report.terminal_returns.len(),
                evicted_sticky_roots = report.evicted_sticky_roots.len(),
                "failing every credit a fenced-out worker group incarnation held; its \
                 admitted successor rejoins the same routing identity"
            );
            for terminal in &report.terminal_returns {
                self.settle(terminal.credit, terminal.kind)?;
            }
        }
        Ok(())
    }

    /// Whether the run still has a worker group that can carry work, counting a
    /// group whose fenced incarnation this issuer reclaimed as present until its
    /// successor's own liveness window expires.
    ///
    /// The replacement drain deregisters the replaced routing identity the
    /// instant admission publishes it — strictly before the admitted successor
    /// has announced on the credit lane — so between those two instants
    /// [`ControllerCreditRouter::registered_worker_groups`](super::router::ControllerCreditRouter::registered_worker_groups)
    /// reads zero even
    /// though the topology is mid-replacement, not empty. The phase loop's
    /// fail-closed check on that count would then fail the whole run with
    /// [`CreditIssuerError::NoWorkerGroups`] on a transient window, and the
    /// default single-worker-group CR shape is exactly the topology where the
    /// replaced group is the last registered one.
    ///
    /// The grace is the same liveness timeout that would have evicted the group
    /// had the drain left it registered: a successor that re-admitted and then
    /// died before announcing is indistinguishable, from the credit lane, from a
    /// group that simply died, and both fail the run after the same silence. A
    /// successor that DOES announce is removed from
    /// `replaced_awaiting_successor` by [`Self::apply_event`]'s
    /// `Registered` arm, so this never extends the window past the announcement.
    /// With no liveness policy installed the run has no timeout-based failure
    /// path at all, so the grace is unbounded there rather than inventing a
    /// second, differently-sized bound.
    fn has_routable_worker_group(&self) -> bool {
        if self.dispatcher.router().registered_worker_groups() > 0 {
            return true;
        }
        let now_ns = self.clock.now_ns();
        self.replaced_awaiting_successor
            .values()
            .any(|drained_at_ns| match self.liveness {
                Some(policy) => {
                    // Non-negative by construction: the drain tick can never be
                    // in the future of the injected clock that stamped it.
                    (now_ns.saturating_sub(*drained_at_ns).max(0) as u64) < policy.timeout_ns
                }
                None => true,
            })
    }

    /// Feed one frame to the router and fold what it meant into run state.
    fn apply_event(&mut self, frame: &WorkerGroupCreditFrame) -> Result<(), CreditIssuerError> {
        // A replacement published by admission settles before the frame that
        // carried the lane alive — ordinarily the successor's own `Connected`
        // — is applied, so the re-announced identity registers fresh rather
        // than no-op-ing as `AlreadyRegistered` over the fenced incarnation's
        // state.
        self.settle_replaced_incarnations()?;
        if let WorkerGroupCreditEvent::NodeRefused { credit, reason, .. } = &frame.event {
            // Only a group this run admitted can fail it.
            if !self
                .dispatcher
                .router()
                .is_registered(frame.worker_group_id)
            {
                return Err(CreditIssuerError::OutsideAdmittedPlan {
                    worker_group_id: frame.worker_group_id,
                    detail: "an agentic node refusal from an unregistered worker group".into(),
                });
            }
            return Err(CreditIssuerError::AgenticNodeRefused {
                worker_group_id: frame.worker_group_id,
                credit: credit.0,
                reason: reason.clone(),
            });
        }
        // A fenced lease's attestation reclaims exactly the worker-attested
        // undrawn credits. Handled here, not by the router: the lease ledger
        // is the issuer's own authority, and the attestation is not a
        // credit-level event the router tracks.
        if let WorkerGroupCreditEvent::RevokeAttestation {
            lease,
            phase,
            undrawn,
            ..
        } = &frame.event
        {
            frame.validate().map_err(CreditTransportError::from)?;
            let admitted = self
                .lease_admissions
                .get(&frame.worker_group_id)
                .ok_or_else(|| {
                    CreditIssuerError::Actuator("unadmitted lease attestation".into())
                })?;
            if lease.member != frame.worker_group_id
                || lease.epoch != admitted.epoch
                || *phase != admitted.phase
                || !self
                    .dispatcher
                    .router()
                    .is_registered(frame.worker_group_id)
            {
                return Err(CreditIssuerError::Actuator(
                    "lease attestation outside active member/phase/epoch".into(),
                ));
            }
            self.lease_ledger
                .revoke_ack(*lease, undrawn.clone())
                .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?;
            for credit in undrawn {
                self.lease_entries.remove(credit);
                let terminal = WorkerGroupCreditFrame::new(
                    frame.worker_group_id,
                    frame.sequence,
                    WorkerGroupCreditEvent::Return(CreditReturnEvent {
                        worker: super::protocol::worker_group_worker_id(frame.worker_group_id),
                        credit: *credit,
                        kind: CreditReturnKind::Cancelled,
                        at: aiperf_workloads::routing::ids::Tick(self.clock.now_ns().max(0) as u64),
                        context_overflow: false,
                        completion_error:
                            aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                        end_conversation_on_truncation: false,
                    }),
                );
                // The exact fenced proof also closes the router reservation
                // and cursor outcome; no continuation may escape a cancelled turn.
                self.apply_event(&terminal)?;
            }
            return Ok(());
        }
        // A loop lane's slice report retires the lane. A report from a group
        // the router already retired is the same benign race every other
        // event from it takes (the router refuses it below), and a late
        // report for a finished phase has nothing left to retire; a
        // registered group naming a lane it never ran fails the run.
        if let WorkerGroupCreditEvent::GraphLoopSlicePassed { phase, lane, .. } = &frame.event
            && self
                .dispatcher
                .router()
                .is_registered(frame.worker_group_id)
            && let Some(active) = self.graph_loop.as_ref()
            && active.phase == *phase
        {
            active
                .lanes
                .borrow_mut()
                .slice_passed(*lane, frame.worker_group_id)?;
        }
        let credit = match &frame.event {
            WorkerGroupCreditEvent::Return(CreditReturnEvent { credit, .. }) => Some(*credit),
            _ => None,
        };
        // Prefill admission, not liveness: the router folds `FirstToken` into a
        // liveness tick and discards which credit it named, but that credit id
        // is exactly what releases a prefill slot. Read before the router sees
        // the frame so an unregistered-sender error cannot skip the release.
        // Released only when the sending group is the one this issuer actually
        // placed the credit on: credit ids are a dense counter from 0, so an
        // unchecked release would let any registered group drain this set by
        // spamming `FirstToken` for ids it never received, uncapping
        // `prefill_concurrency` fleet-wide.
        if let WorkerGroupCreditEvent::FirstToken(event) = &frame.event
            && self.awaiting_first_token.get(&event.credit) == Some(&frame.worker_group_id)
        {
            self.awaiting_first_token.remove(&event.credit);
        }
        // Folded before the router APPLIES the frame, but gated on the
        // sender's registration state: unlike `FirstToken` above, an
        // unregistered-sender error here is not a legitimate window this
        // issuer already produced -- it is a group the router deliberately
        // retired or evicted, and an evicted group must not go on steering
        // every other group's concurrency and rate through unsolicited
        // window reports.
        if let WorkerGroupCreditEvent::AdaptiveWindow(report) = &frame.event
            && self
                .dispatcher
                .router()
                .is_registered(frame.worker_group_id)
        {
            self.fold_adaptive_window(report)?;
        }
        // A Connected declaration is admission-grade provenance: check it
        // against THIS member's admitted plan before the router freezes it as
        // readiness, so a width the member's own partitioned run never resolved
        // cannot become the frozen width later range checks compare against. A
        // refusal freezes nothing, so a corrected declaration still registers.
        if let WorkerGroupCreditEvent::Connected { worker_slots, .. } = &frame.event
            && let Some(plan) = self.peer_plans.get(frame.worker_group_id as usize)
        {
            plan.validate_slots(*worker_slots)
                .map(|_| ())
                .map_err(|error| CreditIssuerError::OutsideAdmittedPlan {
                    worker_group_id: frame.worker_group_id,
                    detail: error.to_string(),
                })?;
        }
        // Sparse NoRequest state is charged against the member's OWN admitted
        // plan: reject a phase or slot outside it before the hint can grow any
        // deferred state. A sender with no frozen width is unregistered and is
        // refused by the router below with its ordinary benign-race handling,
        // unchanged.
        if let WorkerGroupCreditEvent::NoRequest(hint) = &frame.event
            && let Some(plan) = self.peer_plans.get(frame.worker_group_id as usize)
            && let Some(declared) = self
                .dispatcher
                .router()
                .declared_slots(frame.worker_group_id)
        {
            plan.validate_slot(declared, hint.phase, hint.slot)
                .map_err(|error| CreditIssuerError::OutsideAdmittedPlan {
                    worker_group_id: frame.worker_group_id,
                    detail: error.to_string(),
                })?;
        }
        let detail = match &frame.event {
            WorkerGroupCreditEvent::Return(event) => {
                aiperf_workloads::routing::events::ReturnDetail {
                    context_overflow: event.context_overflow,
                    completion_error: event.completion_error,
                    end_conversation_on_truncation: event.end_conversation_on_truncation,
                }
            }
            _ => aiperf_workloads::routing::events::ReturnDetail::default(),
        };
        match self.dispatcher.apply_event(frame) {
            Ok(CreditEventOutcome::Settled { kind }) => {
                if let Some(credit) = credit {
                    self.settle_with_detail(credit, kind, detail)?;
                }
                Ok(())
            }
            // Exhaustive rather than a `_` catch-all, so a future variant
            // added to `CreditEventOutcome` is a compile error here instead
            // of silently falling through unhandled -- the discipline
            // `activation.rs`'s `ControllerRoutingPlan` match already
            // adopts. Each of these is a deliberate no-op from the issuer's
            // perspective: the router already folded whatever state change it
            // represents, and none of them releases a reservation or reports
            // a run-level outcome the way `Settled` does.
            Ok(CreditEventOutcome::Registered) => {
                // An unused ordinary member's idle removal was recoverable and
                // never published to the absorbing collection/phaser ledgers.
                // Its new work and actual partition are therefore still owed.
                let was_idle = self
                    .outcome
                    .idle_evicted_worker_groups
                    .contains(&frame.worker_group_id);
                self.outcome
                    .idle_evicted_worker_groups
                    .retain(|group| *group != frame.worker_group_id);
                // The admitted successor has re-announced on the same routing
                // identity: it is registered again and back under the ordinary
                // sweep and retirement paths, so the drain bookkeeping that
                // exists only to excuse a successor that never announced is
                // done. Dropping it here -- not in
                // [`Self::excuse_vanished_successors`], which only ever sees
                // the groups that never re-announced -- is what keeps a later,
                // unrelated deregistration of the same group from being
                // mistaken for a still-vanished successor.
                let replaced = self
                    .replaced_awaiting_successor
                    .remove(&frame.worker_group_id)
                    .is_some();
                // A returning idle process may already have advanced; a fresh
                // successor starts at zero. Replaying the completed prefix is
                // safe for both: the actual workload ignores phase-behind
                // boundaries, but must receive every still-missing boundary
                // before a later phase's credit can be placed.
                if (was_idle || replaced)
                    && self.phase_boundaries_fired > 0
                    // A graph-phase run's successor catches up through its own
                    // directive setup; a credit-lane PhaseComplete replay would
                    // fault that setup instead of rescuing it.
                    && !self.graph_run
                {
                    // The successor's own phase pipeline starts at phase 0,
                    // but this issuer already fired
                    // `phase_boundaries_fired` boundaries the credit lane will
                    // never replay on its own: the first later boundary would
                    // fault the successor as phase-ahead and it would exit
                    // without a terminal partition, stranding the collection
                    // barrier until the whole-run collect deadline. Queue the
                    // catch-up replay; `service_one_event` drains it with the
                    // send lane this fold does not have.
                    self.pending_boundary_replays
                        .push_back(frame.worker_group_id);
                }
                Ok(())
            }
            Ok(CreditEventOutcome::RegistrationRefused) => Ok(()),
            Ok(CreditEventOutcome::DispatchabilityChanged { .. }) => Ok(()),
            Ok(CreditEventOutcome::Liveness) => {
                if matches!(
                    frame.event,
                    WorkerGroupCreditEvent::GraphPhaseReady { .. }
                        | WorkerGroupCreditEvent::GraphWarmupCompleted { .. }
                        | WorkerGroupCreditEvent::GraphPrefillApplied { .. }
                        | WorkerGroupCreditEvent::GraphWindowFlushed { .. }
                ) {
                    self.graph_control
                        .as_mut()
                        .ok_or_else(|| {
                            CreditIssuerError::Actuator(
                                "graph directive event reached a non-graph issuer".into(),
                            )
                        })?
                        .observe(frame.worker_group_id, &frame.event)
                        .map_err(|error| CreditIssuerError::Actuator(error.to_string()))?;
                }
                Ok(())
            }
            Ok(CreditEventOutcome::AlreadySettled) => Ok(()),
            Ok(CreditEventOutcome::Deferred { .. }) => Ok(()),
            // Discarded outright by design, not merely unhandled: no tally, no
            // log, no capacity adjustment. This issuer places whole credits
            // and learns a worker group is unusable through its terminal
            // returns and the liveness sweep, not through a sub-group local
            // execution-slot loss the group itself already recovers from.
            Ok(CreditEventOutcome::LocalWorkerLost) => Ok(()),
            // The fold already happened above, gated on registration; this arm
            // exists only so the match stays exhaustive.
            Ok(CreditEventOutcome::AdaptiveWindow) => Ok(()),
            // The router has no send lane, so the echo is queued for the one
            // that does. Nothing is settled and no run-level outcome changes.
            Ok(CreditEventOutcome::TimePong {
                sequence,
                sent_at_ns,
            }) => {
                // A worker group serializes its own probes, so it has at most one
                // outstanding ping: replacing any older entry for the same group
                // keeps this queue bounded by the roster rather than by how many
                // pings a group can send before the issuer next services.
                self.pending_time_pongs
                    .retain(|(group, _, _)| *group != frame.worker_group_id);
                self.pending_time_pongs
                    .push_back((frame.worker_group_id, sequence, sent_at_ns));
                Ok(())
            }
            // The benign retire-versus-in-flight-return race documented on
            // `ControllerCreditRouter::retire_worker_group`: the credit's
            // terminal was already minted by the retirement, so the duplicate
            // is discarded rather than counted twice or failing the run.
            Err(CreditTransportError::Router(CreditRouterError::Unregistered(worker))) => {
                tracing::debug!(
                    component = "distributed_credit",
                    %worker,
                    worker_group_id = frame.worker_group_id,
                    frame_sequence = frame.sequence,
                    event_kind = frame.event.diagnostic_kind(),
                    is_registered = self.dispatcher.router().is_registered(frame.worker_group_id),
                    registered_worker_groups = self.dispatcher.router().registered_worker_groups(),
                    "discarding a credit event from an unregistered worker group"
                );
                Ok(())
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Release one credit's slot and let its conversation continue.
    fn settle(
        &mut self,
        credit: CreditId,
        kind: CreditReturnKind,
    ) -> Result<(), CreditIssuerError> {
        self.settle_with_detail(
            credit,
            kind,
            aiperf_workloads::routing::events::ReturnDetail::default(),
        )
    }

    /// [`Self::settle`] with what the executing side reported beyond the kind,
    /// which only a detail-aware cursor reads.
    fn settle_with_detail(
        &mut self,
        credit: CreditId,
        kind: CreditReturnKind,
        detail: aiperf_workloads::routing::events::ReturnDetail,
    ) -> Result<(), CreditIssuerError> {
        let Some(planned) = self.in_flight.remove(&credit) else {
            // A duplicate terminal for a credit already accounted for. The
            // router reports it as `AlreadySettled` and does not release a
            // reservation, so neither does this ledger.
            return Ok(());
        };
        // The prefill fallback: a turn that failed, was cancelled, or produced
        // an empty response never reports a first token, so its terminal is the
        // only thing that can release its prefill slot.
        self.awaiting_first_token.remove(&credit);
        // Router acceptance authenticates this exact terminal. Supplemental
        // lease accounting must not strand its cursor waiting on a return the
        // router will now classify as AlreadySettled. Retain unresolved lease
        // authority/charges on error, finish cursor settlement, then fail the
        // issue loop rather than silently proceeding or reclaiming authority.
        let lease_result = if self.lease_ledger.lease_of(credit).is_some() {
            self.lease_ledger.settle_credit(credit).map(|()| {
                self.lease_entries.remove(&credit);
            })
        } else {
            Ok(())
        };
        if let Some(phase) = self.retired_credit_phases.remove(&credit) {
            // The predecessor has no issuance authority left. Use the cursor's
            // retirement path (not the real terminal counter) to prevent it
            // releasing a continuation into a successor's phase state.
            if let Some(cursor) = self.retired_cursors.get_mut(&phase) {
                cursor.on_settled(&planned, CreditReturnKind::WorkerLoss);
            } else {
                self.cursor
                    .on_settled(&planned, CreditReturnKind::WorkerLoss);
            }
            self.dispatcher
                .router_mut()
                .release_session(&planned.x_correlation_id)
                .map_err(CreditTransportError::from)?;
            self.outcome.record_terminal(kind);
            if !self
                .retired_credit_phases
                .values()
                .any(|owner| *owner == phase)
            {
                self.retired_cursors.remove(&phase);
            }
            return lease_result
                .map_err(|error| CreditIssuerError::LeaseSettlement { credit, error });
        }
        let end_on_truncation = kind == CreditReturnKind::Normal
            && !planned.is_final_turn
            && detail.end_conversation_on_truncation;
        // A worker that refuses a credit before issuing it (it cannot
        // materialize the turn, or its runtime declines it) reports `Failed`
        // with no completion evidence, because no response was executed, and
        // parks no continuation. Every executed failure carries evidence, so
        // this shape is exact. Releasing the next turn would only have the
        // worker refuse it too with "no parked continuation", so the session
        // ends like one whose continuation died with a lost worker. The
        // agentic relay settles its own refusals and is left untouched.
        let refused_before_issue = aiperf_workloads::routing::events::is_refusal_before_issue(
            kind,
            detail.completion_error,
        ) && planned.agentic.is_none();
        let cursor_kind = if refused_before_issue {
            CreditReturnKind::WorkerLoss
        } else {
            kind
        };
        // A session that keeps its remaining turns stays counted whether its
        // settled turn succeeded or not: a failed, cancelled, or rejected turn
        // leaves its worker alive with the continuation parked, so the cursor
        // continues it. Counting such a failure as retirement would mark the
        // phase's session plan sent and stop issuing the continuation the
        // cursor just released.
        //
        // A worker loss is the exception, and it is forced rather than chosen:
        // the parked continuation lived in the fenced incarnation's memory and
        // the router evicts its sticky roots, so a replacement group has
        // nothing to continue and a re-issued turn would be refused. Retiring
        // the session is the only honest outcome.
        let retires_early = end_on_truncation || cursor_kind == CreditReturnKind::WorkerLoss;
        if retires_early && !planned.is_final_turn {
            self.sessions_with_unsent_turns = self.sessions_with_unsent_turns.saturating_sub(1);
        }
        if end_on_truncation {
            let skipped = self.cursor_mut().turns_skipped_on_truncation(&planned);
            let remaining = self.phase_request_cap.map(|cap| {
                cap.saturating_sub(self.phase_issued)
                    .saturating_sub(self.truncation_reserved_requests)
            });
            let attributable = remaining.map_or(skipped, |remaining| skipped.min(remaining));
            let sending_open = self.phase_sending_open
                && self
                    .phase_deadline_ns
                    .is_none_or(|deadline| self.clock.now_ns() < deadline)
                && self
                    .current_phase_adaptive
                    .as_ref()
                    .is_none_or(|adaptive| !adaptive.should_stop_sending());
            // Reservation release above is unconditional. Exported attribution
            // counts only turns the still-open stop condition could have sent;
            // earlier truncations reserve their share of a request cap so
            // competing returns cannot claim it twice.
            if self.current_phase_profiling && sending_open && attributable > 0 {
                self.outcome.sessions_ended_on_truncation += 1;
                self.outcome.turns_skipped_on_truncation = self
                    .outcome
                    .turns_skipped_on_truncation
                    .saturating_add(attributable);
                if self.phase_request_cap.is_some() {
                    self.truncation_reserved_requests = self
                        .truncation_reserved_requests
                        .saturating_add(attributable);
                }
            }
        }
        self.outcome.record_terminal(kind);
        self.cursor_mut().on_settled_with_detail(
            &planned,
            cursor_kind,
            aiperf_workloads::routing::events::ReturnDetail {
                end_conversation_on_truncation: end_on_truncation,
                ..detail
            },
        );
        lease_result.map_err(|error| CreditIssuerError::LeaseSettlement { credit, error })
    }

    fn fence_absent_ordinary_controls(&mut self) -> Result<(), CreditIssuerError> {
        let absent: Vec<_> = self
            .outcome
            .idle_evicted_worker_groups
            .iter()
            .copied()
            .filter(|group| !self.dispatcher.router().is_registered(*group))
            .collect();
        for group in absent {
            self.dispatcher
                .router_mut()
                .fence_worker_group_reconnection(group)
                .map_err(CreditTransportError::from)?;
            // This is final disposition, not recoverable parking. Fence first,
            // stop the actual offered owner second, drop direct cursors last.
            self.dispatcher.sink_mut().retire_worker_group(group)?;
            self.has_control_failure |= self
                .ordinary_controls
                .get(&group)
                .is_some_and(|queue| !queue.is_empty());
            self.ordinary_controls.remove(&group);
        }
        Ok(())
    }

    async fn finalize_ordinary_controls<E: CreditEventSource>(
        &mut self,
        source: &mut E,
    ) -> Result<(), CreditIssuerError> {
        loop {
            self.drain_ready_credit_events(source)?;
            let has_live_controls = self
                .ordinary_controls
                .keys()
                .any(|group| self.dispatcher.router().is_registered(*group));
            if !has_live_controls && self.pending_boundary_replays.is_empty() {
                // No await separates this last queue reconciliation from the
                // fence. An already-ready return wins; a later one is refused.
                return self.fence_absent_ordinary_controls();
            }
            self.replay_missed_phase_boundaries(source).await?;
        }
    }

    /// Retire every still-registered worker group, failing anything they still
    /// hold, and return the completed outcome.
    ///
    /// A transport failure on one group's shutdown frame does not abandon the
    /// terminals that group's retirement already minted: they are folded into
    /// the outcome before the error is logged, because nothing else in the
    /// system can reconstruct them.
    pub async fn shutdown<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        reason: ShutdownReason,
    ) -> IssuerOutcome {
        self.shutdown_with_evidence(source, reason).await.0
    }

    /// Consume the final issuer owner and return its outcome with optional proof
    /// that no ordinary work or control submission remains owned.
    ///
    /// Cleanup has the same bounded, best-effort behavior as [`Self::shutdown`].
    /// Any uncertainty withholds the certificate without replacing the outcome
    /// or the caller's original error. Lease enqueue is never a remote fence:
    /// even a settled lease history is unsupported by this proof today.
    pub async fn finish_issuing<E: CreditEventSource>(
        mut self,
        source: &mut E,
        reason: ShutdownReason,
    ) -> (IssuerOutcome, Option<IssuerNoMoreWorkCertificate>) {
        let (outcome, mut is_certain) = self.shutdown_with_evidence(source, reason).await;
        if is_certain {
            // Final closure is not a claim that Shutdown was processed remotely.
            // All ordinary credits already returned; close local reconnection
            // and the actual adapter owners before destroying the sole issuer.
            for group in 0..self.dispatcher.router().worker_group_count() {
                let closed = self
                    .dispatcher
                    .router_mut()
                    .fence_worker_group_reconnection(group)
                    .map_err(CreditTransportError::from)
                    .and_then(|()| self.dispatcher.sink_mut().retire_worker_group(group));
                if let Err(error) = closed {
                    is_certain = false;
                    tracing::warn!(component = "distributed_credit", worker_group_id = group,
                        %error, "final issuer ownership closure unproved; no certificate issued");
                }
            }
        }
        // A proof must never coexist with an issuer that can be driven again.
        drop(self);
        let certificate = if is_certain {
            Some(IssuerNoMoreWorkCertificate { _closed: () })
        } else {
            None
        };
        (outcome, certificate)
    }

    fn has_unsettled_ownership(&self) -> bool {
        !self.in_flight.is_empty()
            || !self.retired_credit_phases.is_empty()
            || !self.retired_cursors.is_empty()
            || !self.awaiting_first_token.is_empty()
            || !self.lease_entries.is_empty()
            || self.lease_ledger.conservation().live != 0
            || (0..self.dispatcher.router().worker_group_count()).any(|group| {
                self.dispatcher.router().is_registered(group)
                    && !self
                        .dispatcher
                        .router()
                        .active_credits(group)
                        .is_ok_and(|count| count == 0)
            })
    }

    async fn shutdown_with_evidence<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        reason: ShutdownReason,
    ) -> (IssuerOutcome, bool) {
        // Snapshot BEFORE retirement can synthesize local WorkerLoss terminals.
        // Counters becoming balanced during cleanup cannot establish real drain.
        let mut is_certain = reason == ShutdownReason::RunComplete
            && self.normal_run_completed
            && !self.graph_run
            && !self.has_control_failure
            && !self.has_unsettled_ownership()
            && !self
                .warmup_metrics_cancellation
                .as_ref()
                .is_some_and(|run| run.is_cancelled())
            && self.lease_admissions.is_empty()
            && self.lease_ledger.conservation().granted == 0;
        self.normal_run_completed = false;
        // Bound cleanup by the existing controller collection deadline, using
        // this issuer's injected clock. Timeout never certifies a flow receipt.
        let timeout_ns =
            i64::try_from(crate::distributed::controller::collect_timeout().as_nanos())
                .unwrap_or(i64::MAX);
        let deadline_ns = self.clock.now_ns().saturating_add(timeout_ns);
        let mut service_events = true;
        use futures::StreamExt;
        let mut submissions = futures::stream::FuturesUnordered::new();
        if reason == ShutdownReason::RunComplete {
            let deadline = self
                .clock
                .clone()
                .sleep(deadline_ns.saturating_sub(self.clock.now_ns()).max(0));
            tokio::select! {
                result = self.finalize_ordinary_controls(source) => {
                    if let Err(error) = result {
                        is_certain = false;
                        tracing::warn!(component = "distributed_credit", %error,
                            "ordinary control finalization failed during shutdown");
                    }
                }
                () = deadline => {
                    is_certain = false;
                    tracing::warn!(component = "distributed_credit",
                        "ordinary control shutdown deadline elapsed; original owners retained for final retirement");
                }
            }
            // Every phase ran and drained, so the router must stop reading a
            // teardown retirement as a loss. A request-bounded phase
            // legitimately stops mid-conversation, leaving sticky bindings
            // that nothing will ever issue a final turn for; without this,
            // retiring their group at normal completion reported
            // `anomalous: true` on a perfectly clean run. Python's
            // `mark_credits_complete` is called
            // from the same position — the orchestrator, at normal
            // completion.
            self.dispatcher.router_mut().mark_credits_complete();
        }
        // A replaced group whose admitted successor never announced is
        // unregistered, so the retirement loop below cannot see it; excuse it
        // from the collection barriers here rather than leaving collection to
        // wait out the whole-run collect deadline for a partition that can
        // never ship.
        self.excuse_vanished_successors();
        for worker_group_id in 0..self.dispatcher.router().worker_group_count() {
            if !self.dispatcher.router().is_registered(worker_group_id) {
                continue;
            }
            if self
                .lease_entries
                .values()
                .any(|(owner, _)| *owner == worker_group_id)
            {
                is_certain = false;
                // Shutdown requests a fence; enqueue is not proof that remote
                // autonomous draws stopped. Keep router reservations as well
                // as issuer/lease accounting so late real terminals still land.
                let command = super::protocol::RoutedCreditCommand::new(
                    worker_group_id,
                    super::protocol::ControllerCreditCommand::Shutdown { reason },
                );
                let send = self.dispatcher.sink_mut().send_cursor(command);
                submissions.push(Box::pin(async move { (worker_group_id, send.await) })
                    as std::pin::Pin<
                        Box<
                            dyn std::future::Future<
                                    Output = (u32, Result<(), CreditTransportError>),
                                >,
                        >,
                    >);
                continue;
            }
            let (report, send) = match self.dispatcher.retire_cursor(worker_group_id, reason) {
                Ok(pending) => pending,
                Err(failure) => {
                    is_certain = false;
                    tracing::warn!(component = "distributed_credit", worker_group_id,
                        error = %failure.error, "worker group retirement could not be prepared");
                    for terminal in failure
                        .report
                        .iter()
                        .flat_map(|report| &report.terminal_returns)
                    {
                        if self.lease_ledger.lease_of(terminal.credit).is_none()
                            && let Err(error) = self.settle(terminal.credit, terminal.kind)
                        {
                            is_certain = false;
                            tracing::warn!(%error, "shutdown terminal accounting failed");
                        }
                    }
                    continue;
                }
            };
            for terminal in &report.terminal_returns {
                if self.lease_ledger.lease_of(terminal.credit).is_none()
                    && let Err(error) = self.settle(terminal.credit, terminal.kind)
                {
                    is_certain = false;
                    tracing::warn!(%error, "shutdown terminal accounting failed");
                }
            }
            // One owned cursor per frozen member, no spawned tasks. Poll every
            // group under the same total deadline so a hung peer cannot spend
            // every healthy peer's opportunity to receive its Shutdown.
            submissions.push(Box::pin(async move { (worker_group_id, send.await) })
                as std::pin::Pin<
                    Box<dyn std::future::Future<Output = (u32, Result<(), CreditTransportError>)>>,
                >);
        }
        while !submissions.is_empty() {
            let sleep = self
                .clock
                .clone()
                .sleep(deadline_ns.saturating_sub(self.clock.now_ns()).max(0));
            tokio::select! {
                biased;
                result = submissions.next() => {
                    if let Some((worker_group_id, Err(error))) = result {
                        is_certain = false;
                        tracing::warn!(component = "distributed_credit", worker_group_id, %error,
                            "worker group shutdown submission unresolved; retirement terminals retained");
                    }
                }
                () = sleep => {
                    is_certain = false;
                    tracing::warn!(component = "distributed_credit", unresolved = submissions.len(),
                        "credit shutdown deadline elapsed; remote ownership remains unresolved");
                    break;
                }
                result = self.service_one_event(source, 0), if service_events => {
                    if let Err(error) = result {
                        // A failed stream does not cancel other groups' cleanup
                        // cursors or replace the original run error at the caller.
                        tracing::warn!(component = "distributed_credit", %error,
                            "credit shutdown event service stopped; continuing bounded cleanup");
                        is_certain = false;
                        service_events = false;
                    }
                }
            }
        }
        // Cancellation/error cleanup retains original controls until the
        // shutdown sends finish or their existing deadline expires. Never
        // discard an actual offered/direct owner while return is recoverable.
        if let Err(error) = self.drain_ready_credit_events(source) {
            is_certain = false;
            tracing::warn!(component = "distributed_credit", %error, "final credit event reconciliation failed");
        }
        let remaining: Vec<_> = self.ordinary_controls.keys().copied().collect();
        is_certain &= remaining.is_empty();
        for group in remaining {
            let fenced = self
                .dispatcher
                .router_mut()
                .fence_worker_group_reconnection(group);
            match fenced
                .map_err(CreditTransportError::from)
                .and_then(|()| self.dispatcher.sink_mut().retire_worker_group(group))
            {
                Ok(()) => {
                    self.ordinary_controls.remove(&group);
                }
                Err(error) => {
                    is_certain = false;
                    tracing::warn!(component = "distributed_credit", worker_group_id = group, %error, "control owner final retirement failed")
                }
            }
        }
        if let Err(error) = self.fence_absent_ordinary_controls() {
            is_certain = false;
            tracing::warn!(component = "distributed_credit", %error, "absent worker final retirement failed");
        }
        is_certain &= !self.has_control_failure
            && !self.has_unsettled_ownership()
            && !self
                .warmup_metrics_cancellation
                .as_ref()
                .is_some_and(|run| run.is_cancelled())
            && self.ordinary_controls.is_empty()
            && self.pending_boundary_replays.is_empty()
            && self.pending_time_pongs.is_empty()
            && self.pending_time_pong_sends.is_empty()
            && self.replaced_awaiting_successor.is_empty()
            && self.dispatcher.router().registered_worker_groups() == 0;
        (self.outcome.clone(), is_certain)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeSet;
    use std::future::Future;
    use std::pin::Pin;
    use std::time::Duration;

    use crate::distributed::testing::NonvirtualPausedClock;
    use aiperf_workloads::routing::ids::Tick;

    use super::*;
    use crate::distributed::credit::protocol::{
        ControllerCreditCommand, CreditDispatch, ShutdownReason, worker_group_worker_id,
    };
    use crate::distributed::credit::router::ControllerCreditRouter;
    use crate::distributed::credit::transport::{
        LoopbackCommandSink, LoopbackCreditTransport, LoopbackEventSource,
        LoopbackWorkerGroupCredits, WorkerGroupCommandStream, WorkerGroupCreditClient,
        WorkerGroupEventSink,
    };
    use crate::distributed::graph_phase_control::{GraphBarrier, GraphPhaseMode};

    #[tokio::test(start_paused = true)]
    async fn source_failure_is_not_idle_or_successful_phase_completion() {
        struct FailingSource;

        impl ConversationCursor for FailingSource {
            fn next_credit(
                &mut self,
                _: CursorAdmission,
            ) -> Result<Option<PlannedCredit>, CreditIssuerError> {
                self.next_new_session()
            }
            fn next_new_session(&mut self) -> Result<Option<PlannedCredit>, CreditIssuerError> {
                Err(CreditIssuerError::CursorSource(anyhow::anyhow!(
                    "injected source failure"
                )))
            }
            fn return_unplaced(&mut self, _: PlannedCredit) {
                panic!("a failed source must not produce a routable credit");
            }
            fn on_settled(&mut self, _: &PlannedCredit, _: CreditReturnKind) {
                panic!("a failed source has no issued credit to settle");
            }
            fn may_yield_after_a_settlement(&self) -> bool {
                true
            }
        }

        for rate in [None, Some(10.0)] {
            let clock = NonvirtualPausedClock::new();
            let (transport, mut ends) = LoopbackCreditTransport::pair(1);
            let (sink, mut source) = transport.split();
            let dispatcher = ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(1, clock.clone()),
                sink,
            );
            let mut issuer = ControllerCreditIssuer::new(dispatcher, FailingSource, clock);
            issuer.apply_event(&connected(0, 1)).unwrap();
            let error = issuer
                .run(
                    &mut source,
                    &[IssuerPhase {
                        full_pass: None,
                        requests: Some(2),
                        rate_per_sec: rate,
                        ..IssuerPhase::default()
                    }],
                )
                .await
                .unwrap_err();
            assert!(matches!(error, CreditIssuerError::CursorSource(_)));
            let mut lane = ends.pop().unwrap();
            assert!(futures::poll!(WorkerGroupCreditClient::recv(&mut lane)).is_pending());
        }
    }

    #[tokio::test]
    async fn warmup_metrics_gate_holds_successor_credit_emission() {
        use crate::distributed::phaser::{PhaseTransition, Phaser};

        async fn dispatched_before_gate(arm_barrier: bool) -> u64 {
            let clock = NonvirtualPausedClock::new();
            let (transport, _ends) = LoopbackCreditTransport::pair(1);
            let (sink, mut source) = transport.split();
            let dispatcher = ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(1, clock.clone()),
                sink,
            );
            let phaser = Phaser::with_planned_membership(1);
            phaser.advance(PhaseTransition::Started);
            let mut issuer = ControllerCreditIssuer::new(
                dispatcher,
                CorpusConversationCursor::uniform(1, 1),
                clock,
            );
            if arm_barrier {
                issuer = issuer.with_warmup_metrics_barrier(phaser.subscribe());
            }
            issuer.apply_event(&connected(0, 1)).unwrap();
            let phases = vec![
                IssuerPhase {
                    name: "warmup".into(),
                    is_warmup: true,
                    requests: Some(0),
                    ..IssuerPhase::default()
                },
                IssuerPhase {
                    name: "profiling".into(),
                    requests: Some(1),
                    ..IssuerPhase::default()
                },
            ];
            let mut run = Box::pin(issuer.run(&mut source, &phases));
            for _ in 0..8 {
                assert!(futures::poll!(&mut run).is_pending());
            }
            drop(run);
            issuer.next_dispatch_ordinal
        }

        assert_eq!(dispatched_before_gate(true).await, 0);
        assert_eq!(dispatched_before_gate(false).await, 1);
    }

    #[tokio::test]
    async fn agentic_warmup_gate_holds_successor_node_credit_emission() {
        use super::super::super::agentic_routing::AgenticIssuerCommand;
        use crate::distributed::phaser::{PhaseTransition, Phaser};

        async fn dispatched_before_gate(release_gate: bool) -> (u64, Option<u32>) {
            let (mut issuer, mut source, _ends, commands, mut link, _settlements) =
                agentic_controller(1);
            issuer.apply_event(&connected(0, 1)).unwrap();
            let phaser = Phaser::with_planned_membership(1);
            phaser.advance(PhaseTransition::Started);
            let mut issuer = issuer.with_warmup_metrics_barrier(phaser.subscribe());
            let phases = [
                IssuerPhase {
                    name: "warmup".into(),
                    is_warmup: true,
                    ..IssuerPhase::default()
                },
                IssuerPhase {
                    name: "profiling".into(),
                    ..IssuerPhase::default()
                },
            ];
            commands
                .send(AgenticIssuerCommand::PhaseStarted(0))
                .unwrap();
            commands.send(AgenticIssuerCommand::PhaseEnded(0)).unwrap();
            commands
                .send(AgenticIssuerCommand::PhaseStarted(1))
                .unwrap();
            commands
                .send(AgenticIssuerCommand::Issue(agentic_node(4)))
                .unwrap();
            if release_gate {
                phaser.advance(PhaseTransition::PhaseAdvance(
                    crate::kernel::distributed_hooks::server_metrics_warmup_gate("warmup"),
                ));
            }
            let phase_acknowledged = link.phase_acknowledged.subscribe();
            let mut run = Box::pin(issuer.run_agentic(&mut source, &phases, &mut link));
            for _ in 0..8 {
                assert!(futures::poll!(&mut run).is_pending());
            }
            drop(run);
            (issuer.next_dispatch_ordinal, *phase_acknowledged.borrow())
        }

        assert_eq!(dispatched_before_gate(false).await, (0, None));
        assert_eq!(dispatched_before_gate(true).await, (1, Some(0)));
    }

    #[tokio::test]
    async fn agentic_metrics_cohort_enrolls_before_any_phase_started_command() {
        use crate::distributed::phaser::Phaser;
        let (issuer, mut source, _ends, _commands, mut link, _settlements) = agentic_controller(1);
        let phaser = Phaser::with_planned_membership(1);
        let mut issuer = issuer.with_warmup_metrics_barrier(phaser.subscribe());
        let phases = [IssuerPhase {
            name: "typed-warmup".into(),
            is_warmup: true,
            ..Default::default()
        }];
        let mut run = Box::pin(issuer.run_agentic(&mut source, &phases, &mut link));
        assert!(futures::poll!(&mut run).is_pending());
        drop(run);
        assert_eq!(issuer.warmup_metrics_cohort, Some(0));
        assert_eq!(issuer.next_dispatch_ordinal, 0);
        assert!(issuer.warmup_metrics_subscription.is_some());
    }

    #[tokio::test]
    async fn warmup_metrics_cancellation_stops_before_successor_credit() {
        use crate::distributed::phaser::{PhaseTransition, Phaser};

        let clock = NonvirtualPausedClock::new();
        let (transport, _ends) = LoopbackCreditTransport::pair(1);
        let (sink, mut source) = transport.split();
        let dispatcher =
            ControllerCreditDispatcher::new(ControllerCreditRouter::new(1, clock.clone()), sink);
        let phaser = Phaser::with_planned_membership(1);
        phaser.advance(PhaseTransition::Started);
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        cancellation.cancel();
        let mut issuer =
            ControllerCreditIssuer::new(dispatcher, CorpusConversationCursor::uniform(1, 1), clock)
                .with_warmup_metrics_barrier(phaser.subscribe())
                .with_warmup_metrics_cancellation(cancellation);
        issuer.apply_event(&connected(0, 1)).unwrap();
        let phases = [
            IssuerPhase {
                name: "warmup".into(),
                is_warmup: true,
                requests: Some(0),
                ..IssuerPhase::default()
            },
            IssuerPhase {
                name: "profiling".into(),
                requests: Some(1),
                ..IssuerPhase::default()
            },
        ];
        issuer.run(&mut source, &phases).await.unwrap();
        assert_eq!(issuer.next_dispatch_ordinal, 0);
        assert!(issuer.warmup_metrics_subscription.is_some());
        assert_eq!(
            issuer.warmup_metrics_cohort, None,
            "cancelled wait cannot strand the old cohort"
        );
        issuer
            .enroll_warmup_metrics_cohort(&mut source, 1, &phases[1])
            .unwrap();
        assert_eq!(
            issuer.warmup_metrics_cohort, None,
            "an armed subscription cannot terminalize unrelated profiling"
        );
    }

    #[test]
    fn resolved_marker_is_retained_on_unplaced_retry_and_released_continuation() {
        let mut cursor = CorpusConversationCursor::uniform(1, 2);
        let mut first = cursor.next_new_session().unwrap().unwrap();
        first.cache_bust = Some(aiperf_core::model::exchange::cache_bust::CacheBustMarker {
            target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
            text: "[rid:012345abcdef]\n\n".into(),
        });
        cursor.return_unplaced(first.clone());
        let retry = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!(retry, first);
        cursor.on_settled(&retry, CreditReturnKind::Normal);
        let continuation = cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap();
        assert_eq!(continuation.turn_index, 1);
        assert_eq!(continuation.cache_bust, first.cache_bust);
        assert_eq!(cursor.next_session, 1);
    }

    struct HeldSubmission {
        events: tokio::sync::mpsc::Sender<WorkerGroupCreditFrame>,
        dequeued: Rc<tokio::sync::Notify>,
        sequence: Rc<std::cell::Cell<u64>>,
        sent: Rc<RefCell<Vec<ControllerCreditCommand>>>,
    }

    #[async_trait::async_trait(?Send)]
    impl CreditCommandSink for HeldSubmission {
        fn send_cursor(
            &mut self,
            command: super::super::protocol::RoutedCreditCommand,
        ) -> super::super::transport::CreditSend {
            let events = self.events.clone();
            let dequeued = self.dequeued.clone();
            let sequence = self.sequence.clone();
            let sent = self.sent.clone();
            Box::pin(async move {
                let event = match &command.command {
                    ControllerCreditCommand::Credit(dispatch) => {
                        WorkerGroupCreditEvent::Return(CreditReturnEvent {
                            worker: worker_group_worker_id(0),
                            credit: dispatch.credit,
                            kind: CreditReturnKind::Normal,
                            at: Tick(0),
                            context_overflow: false,
                            end_conversation_on_truncation: false,
                            completion_error:
                                aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                        })
                    }
                    _ => WorkerGroupCreditEvent::Pong {
                        worker: worker_group_worker_id(0),
                        ping_at: Tick(0),
                        at: Tick(0),
                    },
                };
                sent.borrow_mut().push(command.command);
                let next = sequence.get();
                sequence.set(next + 1);
                events
                    .send(WorkerGroupCreditFrame::new(0, next, event))
                    .await
                    .map_err(|_| CreditTransportError::Io("test event lane closed".into()))?;
                dequeued.notified().await;
                Ok(())
            })
        }
    }

    struct SubmissionEvents {
        events: tokio::sync::mpsc::Receiver<WorkerGroupCreditFrame>,
        dequeued: Rc<tokio::sync::Notify>,
    }

    #[async_trait::async_trait(?Send)]
    impl CreditEventSource for SubmissionEvents {
        fn take_ready_snapshot(
            &mut self,
        ) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
            let queued = self.events.len();
            let mut frames = Vec::new();
            for _ in 0..queued {
                let Ok(frame) = self.events.try_recv() else {
                    break;
                };
                if !matches!(frame.event, WorkerGroupCreditEvent::Connected { .. }) {
                    self.dequeued.notify_one();
                }
                frames.push(Ok(frame));
            }
            frames
        }

        async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
            let frame = self.events.recv().await;
            if frame.as_ref().is_some_and(|frame| {
                !matches!(frame.event, WorkerGroupCreditEvent::Connected { .. })
            }) {
                self.dequeued.notify_one();
            }
            Ok(frame)
        }
    }

    struct DiscardSink;

    #[async_trait::async_trait(?Send)]
    impl CreditCommandSink for DiscardSink {
        fn send_cursor(
            &mut self,
            _: crate::distributed::credit::protocol::RoutedCreditCommand,
        ) -> crate::distributed::credit::transport::CreditSend {
            Box::pin(async { Ok(()) })
        }
    }

    #[derive(Default)]
    struct LeaseHarness {
        commands: Vec<super::super::protocol::RoutedCreditCommand>,
        ready: std::collections::VecDeque<(u32, CreditId)>,
        held: Option<(u32, CreditId)>,
        hold_first: bool,
        target: usize,
        issued: usize,
        outstanding: BTreeSet<CreditId>,
        peak: usize,
        wait_for_return: bool,
        dequeued: Rc<tokio::sync::Notify>,
        queued: Rc<tokio::sync::Notify>,
    }

    #[derive(Clone)]
    struct LeaseHarnessSink(Rc<RefCell<LeaseHarness>>);
    struct LeaseHarnessEvents(Rc<RefCell<LeaseHarness>>);

    #[async_trait::async_trait(?Send)]
    impl CreditCommandSink for LeaseHarnessSink {
        fn send_cursor(
            &mut self,
            routed: super::super::protocol::RoutedCreditCommand,
        ) -> super::super::transport::CreditSend {
            let state = self.0.clone();
            Box::pin(async move {
                let frame = super::super::protocol::ControllerCreditFrame::new(
                    routed.worker_group_id,
                    0,
                    routed.command,
                );
                let frame = super::super::protocol::decode_controller_frame(&frame.encode()?)?;
                let records = match &frame.command {
                    ControllerCreditCommand::Credit(record) => {
                        std::slice::from_ref(record.as_ref())
                    }
                    ControllerCreditCommand::Grant { records, .. } => records.as_slice(),
                    _ => &[],
                };
                let (wait, dequeued) = {
                    let mut state = state.borrow_mut();
                    for record in records {
                        assert!(
                            state.outstanding.insert(record.credit),
                            "authority cannot duplicate"
                        );
                        state.issued += 1;
                        state.peak = state.peak.max(state.outstanding.len());
                        if state.hold_first && record.credit == CreditId(0) {
                            state.held = Some((frame.worker_group_id, record.credit));
                        } else {
                            state
                                .ready
                                .push_back((frame.worker_group_id, record.credit));
                        }
                    }
                    state
                        .commands
                        .push(super::super::protocol::RoutedCreditCommand::new(
                            frame.worker_group_id,
                            frame.command,
                        ));
                    // Wake a recv parked on an empty queue: the issuer's
                    // non-blocking FIFO drains poll the source with nothing
                    // to reconcile yet, which is pending work, never a stall.
                    state.queued.notify_one();
                    (state.wait_for_return, state.dequeued.clone())
                };
                if wait {
                    dequeued.notified().await;
                }
                Ok(())
            })
        }
    }

    #[async_trait::async_trait(?Send)]
    impl CreditEventSource for LeaseHarnessEvents {
        fn take_ready_snapshot(
            &mut self,
        ) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
            use futures::FutureExt;
            let queued = {
                let state = self.0.borrow();
                state.ready.len()
                    + usize::from(state.issued >= state.target && state.held.is_some())
            };
            // No producer runs during this synchronous fake-source snapshot;
            // preserve recv's accounting and dequeue-notification side effects.
            (0..queued)
                .map(|_| {
                    self.recv()
                        .now_or_never()
                        .expect("captured fake-source frontier is ready")
                        .map(|frame| frame.expect("fake-source frontier cannot close"))
                })
                .collect()
        }

        async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
            let next = loop {
                let next = {
                    let mut state = self.0.borrow_mut();
                    let next = state.ready.pop_front().or_else(|| {
                        if state.issued >= state.target {
                            state.held.take()
                        } else {
                            None
                        }
                    });
                    match next {
                        Some(next) => {
                            assert!(state.outstanding.remove(&next.1));
                            if state.wait_for_return {
                                state.dequeued.notify_one();
                            }
                            break next;
                        }
                        None => state.queued.clone(),
                    }
                };
                // An empty queue is an ordinary state: park until the sink
                // queues the next issue instead of faulting the phase.
                next.notified().await;
            };
            Ok(Some(WorkerGroupCreditFrame::new(
                next.0,
                0,
                WorkerGroupCreditEvent::Return(CreditReturnEvent {
                    worker: worker_group_worker_id(next.0),
                    credit: next.1,
                    kind: CreditReturnKind::Normal,
                    at: Tick(0),
                    context_overflow: false,
                    completion_error:
                        aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                    end_conversation_on_truncation: false,
                }),
            )))
        }
    }

    /// Direct sends remain immediately ready while injected time advances.
    /// The first credit stays held; every later credit queues a real return.
    struct AdvancingDirectSink {
        inner: LeaseHarnessSink,
        clock: Rc<aiperf_core::clock::SimClock>,
        retired: Rc<RefCell<Vec<(u32, usize)>>>,
    }

    impl CreditCommandSink for AdvancingDirectSink {
        fn retire_worker_group(&mut self, group: u32) -> Result<(), CreditTransportError> {
            self.retired
                .borrow_mut()
                .push((group, self.inner.0.borrow().issued));
            self.inner.retire_worker_group(group)
        }

        fn send_cursor(
            &mut self,
            command: super::super::protocol::RoutedCreditCommand,
        ) -> super::super::transport::CreditSend {
            let is_credit = matches!(&command.command, ControllerCreditCommand::Credit(_));
            let send = self.inner.send_cursor(command);
            let clock = self.clock.clone();
            Box::pin(async move {
                send.await?;
                if is_credit {
                    clock.advance_to(clock.now_ns() + 5);
                }
                Ok(())
            })
        }
    }

    #[tokio::test]
    async fn successful_unpaced_direct_issuance_sweeps_a_silent_peer_before_the_budget_ends() {
        use futures::FutureExt;
        const BUDGET: u64 = 32;
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(1);
        let state = Rc::new(RefCell::new(LeaseHarness {
            hold_first: true,
            // Never fabricate a return for the silent member's held credit.
            target: usize::MAX,
            ..Default::default()
        }));
        let retired = Rc::new(RefCell::new(Vec::new()));
        let sink = AdvancingDirectSink {
            inner: LeaseHarnessSink(state.clone()),
            clock: clock.clone(),
            retired: retired.clone(),
        };
        let dispatcher =
            ControllerCreditDispatcher::new(ControllerCreditRouter::new(2, clock.clone()), sink);
        let mut issuer = ControllerCreditIssuer::new(
            dispatcher,
            CorpusConversationCursor::uniform(BUDGET, 1),
            clock,
        )
        .with_liveness(LivenessPolicy {
            timeout_ns: 10,
            sweep_interval_ns: 5,
        });
        for group in 0..2 {
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    0,
                    WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(group),
                        worker_slots: 1,
                        at: Tick(1),
                    },
                ))
                .unwrap();
        }
        let mut source = LeaseHarnessEvents(state.clone());
        issuer
            .run_phase(
                &mut source,
                0,
                &IssuerPhase {
                    requests: Some(BUDGET),
                    concurrency: Some(2),
                    full_pass: None,
                    ..Default::default()
                },
            )
            .now_or_never()
            .expect("ready direct sends and snapshots must not need an event wait")
            .unwrap();
        assert_eq!(issuer.outcome.issued, BUDGET);
        assert_eq!(issuer.outcome.settled(), BUDGET);
        assert_eq!(issuer.outcome.evicted_worker_groups, [0]);
        assert!(issuer.dispatcher.router().is_registered(1));
        let retired = retired.borrow();
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].0, 0);
        assert!(
            (2..=5).contains(&retired[0].1),
            "two-strike confirmation must run during successful issuing, not its tail"
        );
        assert_eq!(state.borrow().issued, BUDGET as usize);
        assert_eq!(state.borrow().peak, 2, "concurrency remains enforced");
    }

    fn lease_admission(
        cap: u32,
        items: usize,
        ceiling: usize,
    ) -> super::super::lease::LeasePhaseAdmission {
        super::super::lease::LeasePhaseAdmission {
            phase: 0,
            epoch: 0,
            expires_in_ns: None,
            concurrency_cap: cap,
            prefill_budget: None,
            max_retained_items: items,
            max_retained_bytes: 1 << 20,
            eager_budget: crate::distributed::credit::protocol::eager::EagerBudget::with_ceiling(
                ceiling, 0, 0, 1,
            )
            .unwrap(),
            max_grant_items: items,
        }
    }

    async fn lease_harness_run(
        groups: u32,
        phase: IssuerPhase,
        admitted: Option<super::super::lease::LeasePhaseAdmission>,
        turns: u32,
        hold_first: bool,
    ) -> (
        ControllerCreditIssuer<LeaseHarnessSink, CorpusConversationCursor>,
        Rc<RefCell<LeaseHarness>>,
    ) {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let state = Rc::new(RefCell::new(LeaseHarness {
            hold_first,
            target: phase.requests.unwrap_or(0) as usize,
            ..LeaseHarness::default()
        }));
        let mut issuer = ControllerCreditIssuer::new(
            ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(groups, clock.clone()),
                LeaseHarnessSink(state.clone()),
            ),
            CorpusConversationCursor::uniform(100, turns),
            clock,
        );
        for group in 0..groups {
            issuer.apply_event(&connected(group, 1)).unwrap();
            if let Some(admission) = admitted {
                issuer.admit_lease_phase(group, admission).unwrap();
            }
        }
        issuer
            .run_phase(&mut LeaseHarnessEvents(state.clone()), 0, &phase)
            .await
            .unwrap();
        (issuer, state)
    }

    #[tokio::test(start_paused = true)]
    async fn early_leased_terminals_during_submission_recompute_global_admission() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let state = Rc::new(RefCell::new(LeaseHarness {
            wait_for_return: true,
            target: 8,
            ..LeaseHarness::default()
        }));
        let mut issuer = ControllerCreditIssuer::new(
            ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(1, clock.clone()),
                LeaseHarnessSink(state.clone()),
            ),
            CorpusConversationCursor::uniform(10, 1),
            clock,
        );
        issuer.apply_event(&connected(0, 1)).unwrap();
        issuer
            .admit_lease_phase(0, lease_admission(1, 8, 1024))
            .unwrap();
        issuer
            .run_phase(
                &mut LeaseHarnessEvents(state.clone()),
                0,
                &IssuerPhase {
                    full_pass: None,
                    requests: Some(8),
                    concurrency: Some(1),
                    ..IssuerPhase::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(issuer.outcome.issued, 8);
        assert_eq!(issuer.outcome.terminals.normal, 8);
        assert_eq!(issuer.lease_ledger.conservation().live, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn ordinary_count_runs_never_activate_leases_without_independent_admission() {
        let (issuer, state) = lease_harness_run(
            2,
            IssuerPhase {
                full_pass: None,
                requests: Some(8),
                concurrency: Some(2),
                ..IssuerPhase::default()
            },
            None,
            1,
            false,
        )
        .await;
        assert_eq!(issuer.outcome.issued, 8);
        assert!(
            state
                .borrow()
                .commands
                .iter()
                .all(|command| !matches!(command.command, ControllerCreditCommand::Grant { .. }))
        );
        assert_eq!(issuer.lease_ledger.conservation().granted, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn leased_stock_consumes_the_single_global_cap_not_one_cap_per_member() {
        let (issuer, state) = lease_harness_run(
            2,
            IssuerPhase {
                full_pass: None,
                requests: Some(12),
                concurrency: Some(1),
                ..IssuerPhase::default()
            },
            Some(lease_admission(1, 8, 1024)),
            1,
            false,
        )
        .await;
        assert_eq!(state.borrow().peak, 1);
        assert_eq!(issuer.outcome.issued, 12);
        assert_eq!(issuer.outcome.terminals.normal, 12);
        assert_eq!(issuer.outcome.placements.values().sum::<u64>(), 12);
        assert_eq!(issuer.in_flight(), 0);
        assert!(issuer.lease_ledger.conservation().holds());
    }

    #[tokio::test(start_paused = true)]
    async fn leased_refill_progresses_while_a_sibling_remains_unreported() {
        let (issuer, state) = lease_harness_run(
            1,
            IssuerPhase {
                full_pass: None,
                requests: Some(10),
                concurrency: Some(2),
                ..IssuerPhase::default()
            },
            Some(lease_admission(2, 8, 1024)),
            1,
            true,
        )
        .await;
        let state = state.borrow();
        assert_eq!(state.peak, 2);
        assert!(
            state
                .commands
                .iter()
                .filter(|command| matches!(command.command, ControllerCreditCommand::Grant { .. }))
                .count()
                > 1
        );
        assert_eq!(issuer.outcome.terminals.normal, 10);
        assert_eq!(issuer.lease_ledger.conservation().live, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn large_phases_mint_independent_eager_leases_and_preserve_seeded_records() {
        let phase = IssuerPhase {
            full_pass: None,
            requests: Some(10_000),
            concurrency: Some(9),
            ..IssuerPhase::default()
        };
        let (ordinary, baseline) = lease_harness_run(1, phase.clone(), None, 1, false).await;
        let admitted = lease_admission(9, 3, 512);
        let (leased, candidate) = lease_harness_run(1, phase, Some(admitted), 1, false).await;
        let flatten = |state: &LeaseHarness| {
            let mut records = state
                .commands
                .iter()
                .flat_map(|routed| match &routed.command {
                    ControllerCreditCommand::Credit(record) => {
                        vec![(routed.worker_group_id, *record.clone())]
                    }
                    ControllerCreditCommand::Grant { records, .. } => records
                        .iter()
                        .cloned()
                        .map(|record| (routed.worker_group_id, record))
                        .collect(),
                    _ => Vec::new(),
                })
                .collect::<Vec<_>>();
            records.sort_by_key(|(_, record)| record.dispatch_ordinal);
            records
        };
        assert_eq!(flatten(&baseline.borrow()), flatten(&candidate.borrow()));
        assert_eq!(
            ordinary.outcome.terminals.normal,
            leased.outcome.terminals.normal
        );
        assert!(candidate.borrow().peak <= 9);
        for routed in &candidate.borrow().commands {
            if let ControllerCreditCommand::Grant { records, .. } = &routed.command {
                assert!(records.len() <= 3);
                assert!(TestIssuer::lease_pack_fits(admitted, records));
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn leased_multiturn_settlement_keeps_cursor_session_and_outcome_semantics() {
        let phase = IssuerPhase {
            full_pass: None,
            requests: Some(6),
            sessions: Some(2),
            concurrency: Some(3),
            ..IssuerPhase::default()
        };
        let (ordinary, baseline) = lease_harness_run(1, phase.clone(), None, 3, false).await;
        let (leased, candidate) =
            lease_harness_run(1, phase, Some(lease_admission(3, 8, 1024)), 3, false).await;
        let identities = |state: &LeaseHarness| {
            let mut sessions = BTreeMap::new();
            for routed in &state.commands {
                let records: Vec<_> = match &routed.command {
                    ControllerCreditCommand::Credit(record) => vec![record.as_ref()],
                    ControllerCreditCommand::Grant { records, .. } => records.iter().collect(),
                    _ => Vec::new(),
                };
                for record in records {
                    sessions
                        .entry(record.conversation_index)
                        .or_insert_with(Vec::new)
                        .push((record.turn_index, record.x_correlation_id.clone()));
                }
            }
            for turns in sessions.values_mut() {
                turns.sort_by_key(|(turn_index, _)| *turn_index);
            }
            sessions
        };
        assert_eq!(
            identities(&baseline.borrow()),
            identities(&candidate.borrow())
        );
        assert_eq!(leased.outcome.issued, 6);
        assert_eq!(
            leased.outcome.terminals.normal,
            ordinary.outcome.terminals.normal
        );
    }

    fn seed_lease(
        issuer: &mut TestIssuer,
        count: usize,
        is_started: bool,
    ) -> super::super::lease::LeaseId {
        issuer.apply_event(&connected(0, 1)).unwrap();
        issuer
            .admit_lease_phase(0, lease_admission(2, 8, 1024))
            .unwrap();
        let mut ids = Vec::new();
        for ordinal in 0..count {
            let planned = issuer
                .cursor_mut()
                .next_credit(CursorAdmission { new_sessions: true })
                .unwrap()
                .unwrap();
            let request = IssueCredit {
                cache_bust: planned.cache_bust.clone(),
                x_correlation_id: planned.x_correlation_id.clone(),
                parent_correlation_id: None,
                conversation_index: planned.conversation_index,
                turn_index: planned.turn_index,
                is_final_turn: planned.is_final_turn,
                has_forks: false,
                dispatch_ordinal: ordinal as u64,
                phase_credit_index: ordinal as u64,
                no_request: false,
                agentic: None,
                graph_loop: None,
            };
            let super::super::router::CreditPlacement::Dispatch(frame) =
                issuer.dispatcher.router_mut().route(&request).unwrap()
            else {
                panic!("dispatch");
            };
            let ControllerCreditCommand::Credit(record) = frame.command else {
                panic!("credit");
            };
            issuer.in_flight.insert(record.credit, planned);
            issuer.awaiting_first_token.insert(record.credit, 0);
            issuer.lease_entries.insert(
                record.credit,
                (0, super::super::lease::retained_entry_bytes(&record)),
            );
            ids.push(record.credit);
        }
        let lease = issuer.lease_ledger.grant(0, None, ids.clone()).unwrap();
        if is_started {
            for credit in ids {
                issuer.lease_ledger.start(lease, credit, Tick(0)).unwrap();
            }
        }
        lease
    }

    fn lease_terminal(credit: CreditId) -> WorkerGroupCreditFrame {
        WorkerGroupCreditFrame::new(
            0,
            0,
            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                worker: worker_group_worker_id(0),
                credit,
                kind: CreditReturnKind::Normal,
                at: Tick(0),
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            }),
        )
    }

    #[test]
    fn leased_terminal_accounting_error_still_settles_cursor_and_retains_authority() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (mut issuer, _, _ends) =
            controller_on(1, CorpusConversationCursor::uniform(1, 2), clock);
        // Inject the inconsistent state a missing ownership transition would
        // leave: the router accepted dispatch, but the lease remains available.
        // This is not a production lease admission or a reclaim proof.
        seed_lease(&mut issuer, 1, false);
        let before = issuer.lease_ledger.conservation();
        let terminal = lease_terminal(CreditId(0));
        let result = issuer.apply_event(&terminal);
        assert!(matches!(
            result,
            Err(CreditIssuerError::LeaseSettlement {
                credit: CreditId(0),
                error: super::super::lease::LeaseError::NotStarted,
            })
        ));
        assert_eq!(
            issuer.in_flight(),
            0,
            "never wait for a terminal the router already consumed"
        );
        assert!(issuer.awaiting_first_token.is_empty());
        assert_eq!(issuer.dispatcher.router().active_credits(0).unwrap(), 0);
        assert_eq!(issuer.outcome.terminals.normal, 1);
        assert!(
            issuer
                .cursor
                .next_credit(CursorAdmission {
                    new_sessions: false
                })
                .unwrap()
                .is_some(),
            "cursor settlement must not be skipped"
        );
        assert_eq!(
            issuer.lease_ledger.conservation(),
            before,
            "an accounting error cannot reclaim authority"
        );
        assert!(issuer.lease_entries.contains_key(&CreditId(0)));
        issuer.apply_event(&terminal).unwrap();
        assert_eq!(
            issuer.outcome.terminals.normal, 1,
            "replay cannot repair or count the terminal twice"
        );
        assert_eq!(issuer.lease_ledger.conservation(), before);
    }

    #[test]
    fn duplicate_leased_return_cannot_settle_a_sibling_or_complete_early() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (mut issuer, _, _ends) =
            controller_on(1, CorpusConversationCursor::uniform(2, 1), clock);
        seed_lease(&mut issuer, 2, true);
        let first = lease_terminal(CreditId(0));
        issuer.apply_event(&first).unwrap();
        issuer.apply_event(&first).unwrap();
        assert_eq!(issuer.outcome.terminals.normal, 1);
        assert_eq!(issuer.in_flight(), 1);
        assert!(issuer.in_flight.contains_key(&CreditId(1)));
        assert!(issuer.awaiting_first_token.contains_key(&CreditId(1)));
        assert_eq!(issuer.dispatcher.router().active_credits(0).unwrap(), 1);
        assert_eq!(issuer.lease_ledger.conservation().live, 1);
        issuer.apply_event(&lease_terminal(CreditId(1))).unwrap();
        assert_eq!(issuer.outcome.terminals.normal, 2);
        assert_eq!(issuer.in_flight(), 0);
        assert_eq!(issuer.lease_ledger.conservation().live, 0);
        assert!(issuer.lease_entries.is_empty());
    }

    #[test]
    fn leased_silence_fails_only_after_confirmed_undelayed_observations_without_reclaim() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (mut issuer, _, _ends) =
            controller_on(1, CorpusConversationCursor::uniform(1, 1), clock.clone());
        seed_lease(&mut issuer, 1, true);
        let before = issuer.lease_ledger.conservation();
        let policy = LivenessPolicy {
            timeout_ns: 1,
            sweep_interval_ns: 10,
        };
        clock.advance_to(20);
        issuer.sweep_stale_worker_groups(policy).unwrap();
        clock.advance_to(100);
        issuer.sweep_stale_worker_groups(policy).unwrap();
        assert!(
            issuer.lease_suspects.is_empty(),
            "own-loop delay forgives observations"
        );
        clock.advance_to(110);
        issuer.sweep_stale_worker_groups(policy).unwrap();
        clock.advance_to(120);
        let error = issuer.sweep_stale_worker_groups(policy).unwrap_err();
        assert!(error.to_string().contains("unresolved lease authority"));
        assert_eq!(issuer.lease_ledger.conservation(), before);
        assert_eq!(issuer.in_flight(), 1);
        assert_eq!(issuer.awaiting_first_token.len(), 1);
        assert!(issuer.dispatcher.router().is_registered(0));
        assert_eq!(issuer.outcome.terminals.total(), 0);
    }

    /// A worker-initiated round-trip probe is queued by the issuer (which owns
    /// no send lane inside `apply_event`) and echoed verbatim once the lane is
    /// available.
    ///
    /// Two probes from the same group also pin the bound: a group serializes its
    /// own probes, so a newer ping supersedes the queued one and the queue stays
    /// sized by the roster rather than by how fast a peer can ping.
    #[tokio::test(start_paused = true)]
    async fn a_round_trip_probe_is_queued_and_echoed_verbatim() {
        let (mut issuer, _source, mut ends) =
            controller(1, CorpusConversationCursor::uniform(1, 1));
        let mut worker = ends.remove(0);
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(0),
                    worker_slots: 1,
                    at: Tick(0),
                },
            ))
            .expect("registers");
        for (sequence, sent_at_ns) in [(7_u64, 1_000_i64), (8, 2_000)] {
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    0,
                    sequence,
                    WorkerGroupCreditEvent::TimePing {
                        worker: worker_group_worker_id(0),
                        sequence,
                        sent_at_ns,
                    },
                ))
                .expect("queues the echo");
        }
        assert_eq!(
            issuer.pending_time_pongs.len(),
            1,
            "a newer probe from the same group supersedes the queued one"
        );
        issuer.drain_time_pongs();
        assert!(issuer.pending_time_pongs.is_empty());
        let echo = worker
            .recv()
            .await
            .expect("the echo was delivered")
            .expect("an echo frame");
        assert_eq!(
            echo.command,
            ControllerCreditCommand::TimePong {
                sequence: 8,
                sent_at_ns: 2_000,
            }
        );
    }

    /// A momentarily full peer lane must not stall the issuer: the drain keeps
    /// the unfinished submission, returns, and resumes the *same* submission on
    /// its next pass rather than allocating a second wire sequence for the echo.
    #[test]
    fn a_backpressured_echo_is_retained_and_resumed_not_resubmitted() {
        use crate::distributed::credit::protocol::RoutedCreditCommand;
        use crate::distributed::credit::transport::{
            ControllerCreditDispatcher, CreditCommandSink, CreditSend,
        };

        /// A sink whose first poll is `Pending` and whose second is `Ready`,
        /// modelling a peer lane that is momentarily full.
        struct FullOnceSink {
            submitted: Rc<Cell<u32>>,
            polls: Rc<Cell<u32>>,
            delivered: Rc<RefCell<Vec<ControllerCreditCommand>>>,
        }

        impl CreditCommandSink for FullOnceSink {
            fn send_cursor(&mut self, command: RoutedCreditCommand) -> CreditSend {
                self.submitted.set(self.submitted.get() + 1);
                let polls = self.polls.clone();
                let delivered = self.delivered.clone();
                Box::pin(async move {
                    std::future::poll_fn(|_| {
                        if polls.replace(polls.get() + 1) == 0 {
                            std::task::Poll::Pending
                        } else {
                            std::task::Poll::Ready(())
                        }
                    })
                    .await;
                    delivered.borrow_mut().push(command.command);
                    Ok(())
                })
            }
        }

        let submitted = Rc::new(Cell::new(0));
        let polls = Rc::new(Cell::new(0));
        let delivered: Rc<RefCell<Vec<ControllerCreditCommand>>> = Rc::default();
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let router = ControllerCreditRouter::new(1, clock.clone());
        let dispatcher = ControllerCreditDispatcher::new(
            router,
            FullOnceSink {
                submitted: submitted.clone(),
                polls,
                delivered: delivered.clone(),
            },
        );
        let mut issuer =
            ControllerCreditIssuer::new(dispatcher, CorpusConversationCursor::uniform(1, 1), clock);
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(0),
                    worker_slots: 1,
                    at: Tick(0),
                },
            ))
            .expect("registers");
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                1,
                WorkerGroupCreditEvent::TimePing {
                    worker: worker_group_worker_id(0),
                    sequence: 5,
                    sent_at_ns: 500,
                },
            ))
            .expect("queues the echo");

        // First pass: the lane is full, so the entry and its submission stay.
        issuer.drain_time_pongs();
        assert_eq!(issuer.pending_time_pongs.len(), 1, "the echo is retained");
        assert!(
            issuer.pending_time_pong_sends.contains_key(&0),
            "the unfinished submission is kept, not dropped"
        );
        assert!(delivered.borrow().is_empty());

        // Second pass: the lane drains and the same submission completes.
        issuer.drain_time_pongs();
        assert!(issuer.pending_time_pongs.is_empty());
        assert!(issuer.pending_time_pong_sends.is_empty());
        assert_eq!(
            submitted.get(),
            1,
            "the echo is submitted once, not re-created after backpressure"
        );
        assert_eq!(
            delivered.borrow().as_slice(),
            &[ControllerCreditCommand::TimePong {
                sequence: 5,
                sent_at_ns: 500,
            }]
        );
    }

    /// One group whose lane stays full must not starve another group's echo.
    ///
    /// A single issuer-wide submission slot would be resumed and returned on
    /// every pass before the healthy peer was ever reached, so that peer would
    /// exhaust its probe rounds and keep a stale baseline or the raw-offset
    /// fallback.
    #[test]
    fn a_stuck_peer_does_not_starve_another_groups_echo() {
        use crate::distributed::credit::protocol::RoutedCreditCommand;
        use crate::distributed::credit::transport::{
            ControllerCreditDispatcher, CreditCommandSink, CreditSend,
        };

        /// Group `stuck` never accepts; every other group accepts immediately.
        struct StuckGroupSink {
            stuck: u32,
            delivered: Rc<RefCell<Vec<(u32, ControllerCreditCommand)>>>,
        }

        impl CreditCommandSink for StuckGroupSink {
            fn send_cursor(&mut self, command: RoutedCreditCommand) -> CreditSend {
                let delivered = self.delivered.clone();
                let stuck = self.stuck;
                Box::pin(async move {
                    if command.worker_group_id == stuck {
                        std::future::poll_fn(|_| std::task::Poll::<()>::Pending).await;
                    }
                    delivered
                        .borrow_mut()
                        .push((command.worker_group_id, command.command));
                    Ok(())
                })
            }
        }

        let delivered: Rc<RefCell<Vec<(u32, ControllerCreditCommand)>>> = Rc::default();
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let router = ControllerCreditRouter::new(2, clock.clone());
        let dispatcher = ControllerCreditDispatcher::new(
            router,
            StuckGroupSink {
                stuck: 0,
                delivered: delivered.clone(),
            },
        );
        let mut issuer =
            ControllerCreditIssuer::new(dispatcher, CorpusConversationCursor::uniform(1, 1), clock);
        for worker_group_id in 0..2 {
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    worker_group_id,
                    0,
                    WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(worker_group_id),
                        worker_slots: 1,
                        at: Tick(0),
                    },
                ))
                .expect("registers");
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    worker_group_id,
                    1,
                    WorkerGroupCreditEvent::TimePing {
                        worker: worker_group_worker_id(worker_group_id),
                        sequence: 10 + u64::from(worker_group_id),
                        sent_at_ns: 100,
                    },
                ))
                .expect("queues the echo");
        }

        issuer.drain_time_pongs();

        assert_eq!(
            delivered.borrow().as_slice(),
            &[(
                1,
                ControllerCreditCommand::TimePong {
                    sequence: 11,
                    sent_at_ns: 100,
                }
            )],
            "the healthy peer's echo is delivered even though group 0 is stuck"
        );
        assert_eq!(
            issuer.pending_time_pongs.len(),
            1,
            "only the stuck peer's entry remains queued"
        );
        assert_eq!(
            issuer.pending_time_pongs.front().map(|entry| entry.0),
            Some(0)
        );
        assert!(issuer.pending_time_pong_sends.contains_key(&0));
        assert!(!issuer.pending_time_pong_sends.contains_key(&1));
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_submission_is_not_a_lease_death_or_reclaim_certificate() {
        let (mut issuer, mut source, _ends) =
            controller(1, CorpusConversationCursor::uniform(1, 1));
        seed_lease(&mut issuer, 1, true);
        let before = issuer.lease_ledger.conservation();
        issuer
            .shutdown(&mut source, ShutdownReason::ControllerFailure)
            .await;
        assert_eq!(issuer.lease_ledger.conservation(), before);
        assert_eq!(issuer.in_flight(), 1);
        assert_eq!(issuer.awaiting_first_token.len(), 1);
        assert!(issuer.dispatcher.router().is_registered(0));
        assert_eq!(issuer.outcome.terminals.total(), 0);
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                1,
                WorkerGroupCreditEvent::Return(CreditReturnEvent {
                    worker: worker_group_worker_id(0),
                    credit: CreditId(0),
                    kind: CreditReturnKind::Cancelled,
                    at: Tick(1),
                    context_overflow: false,
                    completion_error:
                        aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                    end_conversation_on_truncation: false,
                }),
            ))
            .unwrap();
        assert_eq!(
            issuer.lease_ledger.conservation().live,
            0,
            "a late actual terminal can still reconcile"
        );
        assert_eq!(issuer.in_flight(), 0);
    }

    #[test]
    fn forged_lease_fences_cannot_reclaim_or_release_cursor_authority() {
        let (mut issuer, _, _ends) = controller_on(
            1,
            CorpusConversationCursor::uniform(1, 1),
            crate::distributed::frozen_clock::FrozenClock::new(),
        );
        let lease = seed_lease(&mut issuer, 1, true);
        issuer.lease_ledger.revoke(lease).unwrap();
        let before = issuer.lease_ledger.conservation();
        for (phase, forged) in [
            (1, lease),
            (0, super::super::lease::LeaseId { epoch: 1, ..lease }),
        ] {
            let frame = WorkerGroupCreditFrame::new(
                0,
                1,
                WorkerGroupCreditEvent::RevokeAttestation {
                    worker: worker_group_worker_id(0),
                    lease: forged,
                    phase,
                    undrawn: vec![CreditId(0)],
                    at: Tick(1),
                },
            );
            assert!(issuer.apply_event(&frame).is_err());
            assert_eq!(issuer.lease_ledger.conservation(), before);
            assert_eq!(issuer.in_flight(), 1);
        }
        let exact = WorkerGroupCreditFrame::new(
            0,
            2,
            WorkerGroupCreditEvent::RevokeAttestation {
                worker: worker_group_worker_id(0),
                lease,
                phase: 0,
                undrawn: vec![CreditId(0)],
                at: Tick(2),
            },
        );
        issuer.apply_event(&exact).unwrap();
        assert_eq!(issuer.lease_ledger.conservation().reclaimed, 1);
        assert_eq!(issuer.in_flight(), 0);
        assert_eq!(issuer.awaiting_first_token.len(), 0);
        assert_eq!(issuer.outcome.terminals.total(), 1);
    }

    fn no_request(group: u32, phase: u32, slot: u32) -> WorkerGroupCreditFrame {
        WorkerGroupCreditFrame::new(
            group,
            1,
            WorkerGroupCreditEvent::NoRequest(super::super::protocol::SlotNoRequestEvent {
                phase,
                slot,
                event: aiperf_workloads::routing::events::NoRequestEvent {
                    worker: worker_group_worker_id(group),
                    at: Tick(0),
                },
            }),
        )
    }

    fn connected(group: u32, worker_slots: u32) -> WorkerGroupCreditFrame {
        WorkerGroupCreditFrame::new(
            group,
            0,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(group),
                worker_slots,
                at: Tick(0),
            },
        )
    }

    /// A member's peer plan carrying an exact controller-resolved width: the
    /// member's `Connected` must declare precisely it.
    fn fixed_plan(slots: u32) -> CreditPeerPlan {
        CreditPeerPlan {
            slot_policy: super::super::protocol::flow::SlotPolicy::FixedResolved(
                std::num::NonZeroU32::new(slots).expect("test width is nonzero"),
            ),
            phase_count: 1,
            retention: vec![super::super::protocol::flow::AuthoredRetention::Unbounded],
        }
    }

    /// A member's peer plan for an unset authored width: the peer declares its
    /// own host-resolved width, and any in-range declaration is in-plan.
    fn auto_plan() -> CreditPeerPlan {
        CreditPeerPlan {
            slot_policy: super::super::protocol::flow::SlotPolicy::AutoPeerDeclared {
                min: std::num::NonZeroU32::new(1).expect("floor is nonzero"),
                max: std::num::NonZeroU32::new(u32::MAX).expect("cap is nonzero"),
            },
            phase_count: 1,
            retention: vec![super::super::protocol::flow::AuthoredRetention::Unbounded],
        }
    }

    /// A member's `Connected` declaration is checked against ITS OWN admitted
    /// plan before the router freezes it as readiness: a wrong width is an
    /// integrity fault that freezes nothing, so the member's corrected
    /// declaration still registers.
    #[test]
    fn a_connected_declaration_is_checked_against_the_members_own_plan_before_registration() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let mut issuer = ControllerCreditIssuer::new(
            ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(2, clock.clone()),
                DiscardSink,
            ),
            CorpusConversationCursor::uniform(1, 1),
            clock,
        )
        // Per-member plans differ: group 0 resolved width 2, group 1 width 3.
        // A single controller-global plan cannot express this.
        .with_peer_plans(vec![fixed_plan(2), fixed_plan(3)]);
        issuer
            .apply_event(&connected(0, 2))
            .expect("a declaration matching the member's own plan registers");
        assert!(
            matches!(
                issuer.apply_event(&connected(1, 2)),
                Err(CreditIssuerError::OutsideAdmittedPlan {
                    worker_group_id: 1,
                    ..
                })
            ),
            "group 1's plan resolved width 3; declaring 2 is outside it"
        );
        assert!(
            matches!(
                issuer.apply_event(&connected(1, 0)),
                Err(CreditIssuerError::OutsideAdmittedPlan {
                    worker_group_id: 1,
                    ..
                })
            ),
            "a zero width is invalid against any plan"
        );
        assert_eq!(
            issuer.dispatcher().router().declared_slots(1),
            None,
            "a refused declaration must not become the frozen width"
        );
        issuer
            .apply_event(&connected(1, 3))
            .expect("the corrected declaration still registers");
    }

    /// Under a peer-declared (AUTO) width the plan accepts any nonzero
    /// declaration, so the FIRST declaration freezes the width and a later
    /// conflicting one remains the router's integrity fault.
    #[test]
    fn a_conflicting_connected_stays_a_router_integrity_fault_under_peer_declared_widths() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let mut issuer = ControllerCreditIssuer::new(
            ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(1, clock.clone()),
                DiscardSink,
            ),
            CorpusConversationCursor::uniform(1, 1),
            clock,
        )
        .with_peer_plans(vec![auto_plan()]);
        issuer
            .apply_event(&connected(0, 2))
            .expect("the first peer-declared width freezes");
        assert!(
            matches!(
                issuer.apply_event(&connected(0, 5)),
                Err(CreditIssuerError::Transport(CreditTransportError::Router(
                    super::super::router::CreditRouterError::ConflictingWorkerWidth { .. }
                )))
            ),
            "a conflicting redeclaration is refused, not silently rewritten"
        );
    }

    /// With an admitted peer plan bound, a NoRequest hint naming a phase or
    /// local slot outside it is an integrity fault: sparse per-slot state is
    /// charged against the plan, so out-of-range hints can never grow it.
    #[test]
    fn a_no_request_hint_is_range_checked_against_the_admitted_plan() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let mut issuer = ControllerCreditIssuer::new(
            ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(1, clock.clone()),
                DiscardSink,
            ),
            CorpusConversationCursor::uniform(1, 1),
            clock,
        )
        .with_peer_plans(vec![auto_plan()]);
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(0),
                    worker_slots: 2,
                    at: Tick(0),
                },
            ))
            .expect("registers");
        // The last in-range slot applies; its deferral is recorded once.
        issuer.apply_event(&no_request(0, 0, 1)).expect("in range");
        assert!(matches!(
            issuer.apply_event(&no_request(0, 0, 2)),
            Err(CreditIssuerError::OutsideAdmittedPlan {
                worker_group_id: 0,
                ..
            })
        ));
        assert!(matches!(
            issuer.apply_event(&no_request(0, 1, 0)),
            Err(CreditIssuerError::OutsideAdmittedPlan {
                worker_group_id: 0,
                ..
            })
        ));
    }

    /// Without an admitted peer plan there is no range claim to enforce: the
    /// hint defers exactly as before, honestly unbounded.
    #[test]
    fn a_no_request_hint_without_an_admitted_plan_carries_no_range_claim() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let mut issuer = ControllerCreditIssuer::new(
            ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(1, clock.clone()),
                DiscardSink,
            ),
            CorpusConversationCursor::uniform(1, 1),
            clock,
        );
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(0),
                    worker_slots: 1,
                    at: Tick(0),
                },
            ))
            .expect("registers");
        issuer
            .apply_event(&no_request(0, 7, 9))
            .expect("no plan, no range claim");
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn pending_issue_services_the_exact_early_return_without_losing_credit_ownership() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (events, receive) = tokio::sync::mpsc::channel(1);
        let dequeued = Rc::new(tokio::sync::Notify::new());
        let sent = Rc::new(RefCell::new(Vec::new()));
        let dispatcher = ControllerCreditDispatcher::new(
            ControllerCreditRouter::new(1, clock.clone()),
            HeldSubmission {
                events: events.clone(),
                dequeued: dequeued.clone(),
                sequence: Rc::new(std::cell::Cell::new(1)),
                sent: sent.clone(),
            },
        );
        let mut issuer =
            ControllerCreditIssuer::new(dispatcher, CorpusConversationCursor::uniform(2, 1), clock);
        let mut source = SubmissionEvents {
            events: receive,
            dequeued,
        };
        events
            .send(WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(0),
                    worker_slots: 1,
                    at: Tick(0),
                },
            ))
            .await
            .unwrap();
        issuer
            .await_worker_groups(&mut source, 1, 100)
            .await
            .unwrap();
        let outcome = crate::distributed::testing::paused_timeout(
            Duration::from_secs(2),
            issuer.run(
                &mut source,
                &[IssuerPhase {
                    full_pass: None,
                    requests: Some(2),
                    concurrency: Some(1),
                    ..Default::default()
                }],
            ),
        )
        .await
        .expect("transport backpressure must keep servicing events")
        .unwrap();
        assert_eq!(outcome.issued, 2);
        assert_eq!(outcome.terminals.normal, 2);
        assert_eq!(
            issuer.in_flight(),
            0,
            "early returns must settle the already accepted credit"
        );
        crate::distributed::testing::paused_timeout(
            Duration::from_secs(2),
            issuer.broadcast_adaptive_sustain(&mut source, 0),
        )
        .await
        .unwrap()
        .unwrap();
        let (final_outcome, certificate) = crate::distributed::testing::paused_timeout(
            Duration::from_secs(2),
            issuer.finish_issuing(&mut source, ShutdownReason::RunComplete),
        )
        .await
        .expect("shutdown must service the event needed to submit it");
        let certificate = certificate.expect("normally drained ordinary work certifies");
        let _shared_certificate = certificate.clone();
        assert_eq!(final_outcome.terminals.normal, 2);
        assert_eq!(final_outcome.terminals.total(), 2);
        let commands = sent.borrow();
        assert!(matches!(
            commands[2],
            ControllerCreditCommand::PhaseComplete { phase: 0 }
        ));
        assert!(matches!(
            commands[3],
            ControllerCreditCommand::AdaptiveSustain { phase: 0 }
        ));
        assert!(matches!(
            commands[4],
            ControllerCreditCommand::Shutdown {
                reason: ShutdownReason::RunComplete
            }
        ));
    }

    /// Scripted snapshot failure, armed only when Shutdown is actually polled.
    struct CertificateEvents(Rc<std::cell::Cell<bool>>);

    #[async_trait::async_trait(?Send)]
    impl CreditEventSource for CertificateEvents {
        fn take_ready_snapshot(
            &mut self,
        ) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
            if self.0.replace(false) {
                vec![Err(CreditTransportError::Io(
                    "reconciliation failed".into(),
                ))]
            } else {
                Vec::new()
            }
        }

        async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
            std::future::pending().await
        }
    }

    #[derive(Clone, Copy)]
    enum CertificateFault {
        None,
        FailedShutdown,
        HungShutdown,
        Reconciliation,
        Retirement,
    }

    struct CertificateSink {
        fault: CertificateFault,
        reconciliation_failed: Rc<std::cell::Cell<bool>>,
    }

    #[async_trait::async_trait(?Send)]
    impl CreditCommandSink for CertificateSink {
        fn send_cursor(
            &mut self,
            command: super::super::protocol::RoutedCreditCommand,
        ) -> super::super::transport::CreditSend {
            let fault = self.fault;
            let reconciliation_failed = self.reconciliation_failed.clone();
            Box::pin(async move {
                if matches!(command.command, ControllerCreditCommand::Shutdown { .. }) {
                    match fault {
                        CertificateFault::FailedShutdown => {
                            return Err(CreditTransportError::Io("shutdown failed".into()));
                        }
                        CertificateFault::HungShutdown => std::future::pending::<()>().await,
                        CertificateFault::Reconciliation => reconciliation_failed.set(true),
                        CertificateFault::None | CertificateFault::Retirement => {}
                    }
                }
                Ok(())
            })
        }

        fn retire_worker_group(&mut self, _: u32) -> Result<(), CreditTransportError> {
            if matches!(self.fault, CertificateFault::Retirement) {
                Err(CreditTransportError::Io("adapter retirement failed".into()))
            } else {
                Ok(())
            }
        }
    }

    fn certificate_fixture(
        clock: Rc<aiperf_core::clock::SimClock>,
        fault: CertificateFault,
    ) -> (
        ControllerCreditIssuer<CertificateSink, CorpusConversationCursor>,
        CertificateEvents,
    ) {
        let reconciliation_failed = Rc::new(std::cell::Cell::new(false));
        let mut issuer = ControllerCreditIssuer::new(
            ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(1, clock.clone()),
                CertificateSink {
                    fault,
                    reconciliation_failed: reconciliation_failed.clone(),
                },
            ),
            CorpusConversationCursor::uniform(1, 1),
            clock,
        );
        issuer.apply_event(&connected(0, 1)).unwrap();
        (issuer, CertificateEvents(reconciliation_failed))
    }

    #[tokio::test]
    async fn no_more_work_certificate_requires_normal_run_and_shutdown() {
        for reason in [
            ShutdownReason::RunComplete,
            ShutdownReason::Cancelled,
            ShutdownReason::ControllerFailure,
        ] {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let (mut issuer, mut source) = certificate_fixture(clock, CertificateFault::None);
            issuer.run(&mut source, &[]).await.unwrap();
            let (outcome, certificate) = issuer.finish_issuing(&mut source, reason).await;
            assert_eq!(certificate.is_some(), reason == ShutdownReason::RunComplete);
            assert_eq!(outcome, IssuerOutcome::default());
        }
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (issuer, mut source) = certificate_fixture(clock, CertificateFault::None);
        let (_, certificate) = issuer
            .finish_issuing(&mut source, ShutdownReason::RunComplete)
            .await;
        assert!(
            certificate.is_none(),
            "a reason is not evidence of a completed run"
        );
    }

    #[tokio::test]
    async fn no_more_work_certificate_rejects_swallowed_warmup_cancellation() {
        use crate::distributed::phaser::{PhaseTransition, Phaser};
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (issuer, mut source) = certificate_fixture(clock, CertificateFault::None);
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let phaser = Phaser::with_planned_membership(1);
        phaser.advance(PhaseTransition::Started);
        let mut issuer = issuer
            .with_warmup_metrics_barrier(phaser.subscribe())
            .with_warmup_metrics_cancellation(cancellation.clone());
        cancellation.cancel();
        issuer
            .run(
                &mut source,
                &[IssuerPhase {
                    name: "warmup".into(),
                    is_warmup: true,
                    requests: Some(0),
                    ..Default::default()
                }],
            )
            .await
            .expect("existing warmup cancellation remains a successful cleanup outcome");
        let (_, certificate) = issuer
            .finish_issuing(&mut source, ShutdownReason::RunComplete)
            .await;
        assert!(certificate.is_none());
    }

    #[tokio::test]
    async fn no_more_work_certificate_retains_best_effort_control_failure_evidence() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (mut issuer, mut source) = certificate_fixture(clock, CertificateFault::None);
        issuer.queue_ordinary_controls(
            BTreeMap::from([(
                0,
                Box::pin(async { Err(CreditTransportError::Io("ordinary control failed".into())) })
                    as super::super::transport::CreditSend,
            )]),
            0,
            "scripted ordinary control",
        );
        issuer.run(&mut source, &[]).await.unwrap();
        assert!(issuer.ordinary_controls.is_empty());
        let (_, certificate) = issuer
            .finish_issuing(&mut source, ShutdownReason::RunComplete)
            .await;
        assert!(
            certificate.is_none(),
            "discarding a failed cursor cannot erase uncertainty"
        );
    }

    #[tokio::test]
    async fn no_more_work_certificate_rejects_cleanup_failures_and_final_reconciliation() {
        for fault in [
            CertificateFault::FailedShutdown,
            CertificateFault::Reconciliation,
            CertificateFault::Retirement,
        ] {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let (mut issuer, mut source) = certificate_fixture(clock, fault);
            issuer.run(&mut source, &[]).await.unwrap();
            let (outcome, certificate) = issuer
                .finish_issuing(&mut source, ShutdownReason::RunComplete)
                .await;
            assert!(certificate.is_none());
            assert_eq!(
                outcome,
                IssuerOutcome::default(),
                "cleanup outcomes stay unchanged"
            );
        }
    }

    #[tokio::test]
    async fn no_more_work_certificate_rejects_finalization_error_even_when_later_drain_succeeds() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (mut issuer, mut source) = certificate_fixture(clock, CertificateFault::None);
        issuer.run(&mut source, &[]).await.unwrap();
        source.0.set(true);
        let (_, certificate) = issuer
            .finish_issuing(&mut source, ShutdownReason::RunComplete)
            .await;
        assert!(certificate.is_none());
        assert!(!source.0.get(), "the injected one-shot error was consumed");
    }

    #[tokio::test]
    async fn no_more_work_certificate_rejects_retained_owners_despite_balanced_counters() {
        for owner_kind in 0..4 {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let (mut issuer, mut source) = certificate_fixture(clock, CertificateFault::None);
            issuer.run(&mut source, &[]).await.unwrap();
            match owner_kind {
                0 => {
                    let planned = issuer.cursor.next_new_session().unwrap().unwrap();
                    issuer.in_flight.insert(CreditId(0), planned);
                }
                1 => {
                    issuer.retired_credit_phases.insert(CreditId(0), 0);
                }
                2 => {
                    issuer
                        .retired_cursors
                        .insert(0, Box::new(CorpusConversationCursor::uniform(1, 1)));
                }
                _ => {
                    issuer.awaiting_first_token.insert(CreditId(0), 0);
                }
            }
            assert_eq!(issuer.outcome.issued, issuer.outcome.settled());
            let (_, certificate) = issuer
                .finish_issuing(&mut source, ShutdownReason::RunComplete)
                .await;
            assert!(certificate.is_none());
        }
    }

    #[tokio::test]
    async fn no_more_work_certificate_rejects_control_and_shutdown_deadlines() {
        use futures::FutureExt;
        for has_hung_control in [true, false] {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let fault = if has_hung_control {
                CertificateFault::None
            } else {
                CertificateFault::HungShutdown
            };
            let (mut issuer, mut source) = certificate_fixture(clock.clone(), fault);
            issuer.run(&mut source, &[]).await.unwrap();
            if has_hung_control {
                issuer.queue_ordinary_controls(
                    BTreeMap::from([(
                        0,
                        Box::pin(std::future::pending()) as super::super::transport::CreditSend,
                    )]),
                    0,
                    "hung ordinary control",
                );
            }
            let mut finishing =
                Box::pin(issuer.finish_issuing(&mut source, ShutdownReason::RunComplete));
            assert!(finishing.as_mut().now_or_never().is_none());
            let timeout =
                i64::try_from(crate::distributed::controller::collect_timeout().as_nanos())
                    .unwrap();
            clock.advance_to(timeout.saturating_add(1));
            let (outcome, certificate) = finishing.await;
            assert!(certificate.is_none());
            assert_eq!(outcome, IssuerOutcome::default());
        }
    }

    #[tokio::test]
    async fn no_more_work_certificate_rejects_active_and_settled_lease_histories() {
        for has_settled in [false, true] {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let (mut issuer, mut source, _ends) =
                controller_on(1, CorpusConversationCursor::uniform(1, 1), clock);
            issuer.run(&mut source, &[]).await.unwrap();
            seed_lease(&mut issuer, 1, true);
            if has_settled {
                issuer.apply_event(&lease_terminal(CreditId(0))).unwrap();
                issuer.lease_admissions.clear();
                assert!(!issuer.has_unsettled_ownership());
            }
            let (_, certificate) = issuer
                .finish_issuing(&mut source, ShutdownReason::RunComplete)
                .await;
            assert!(
                certificate.is_none(),
                "enqueue and balanced lease counters are not real fence proof"
            );
        }
    }

    struct HungFirstShutdown(Rc<RefCell<Vec<u32>>>);

    #[async_trait::async_trait(?Send)]
    impl CreditCommandSink for HungFirstShutdown {
        fn send_cursor(
            &mut self,
            command: super::super::protocol::RoutedCreditCommand,
        ) -> super::super::transport::CreditSend {
            let sent = self.0.clone();
            Box::pin(async move {
                sent.borrow_mut().push(command.worker_group_id);
                if command.worker_group_id == 0 {
                    std::future::pending::<()>().await;
                }
                Ok(())
            })
        }
    }

    struct ClosedSubmissionEvents;

    #[async_trait::async_trait(?Send)]
    impl CreditEventSource for ClosedSubmissionEvents {
        fn take_ready_snapshot(
            &mut self,
        ) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
            Vec::new()
        }

        async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
            Ok(None)
        }
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn shutdown_polls_healthy_members_despite_a_hung_first_peer_and_closed_event_stream() {
        use futures::FutureExt;
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let sent = Rc::new(RefCell::new(Vec::new()));
        let mut dispatcher = ControllerCreditDispatcher::new(
            ControllerCreditRouter::new(2, clock.clone()),
            HungFirstShutdown(sent.clone()),
        );
        for group in 0..2 {
            dispatcher
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    0,
                    WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(group),
                        worker_slots: 1,
                        at: Tick(0),
                    },
                ))
                .unwrap();
        }
        let mut issuer = ControllerCreditIssuer::new(
            dispatcher,
            CorpusConversationCursor::uniform(1, 1),
            clock.clone(),
        );
        let mut events = ClosedSubmissionEvents;
        let mut shutdown =
            Box::pin(issuer.shutdown(&mut events, ShutdownReason::ControllerFailure));
        assert!(shutdown.as_mut().now_or_never().is_none());
        assert_eq!(
            *sent.borrow(),
            vec![0, 1],
            "a stalled peer cannot starve another shutdown"
        );
        let timeout =
            i64::try_from(crate::distributed::controller::collect_timeout().as_nanos()).unwrap();
        clock.advance_to(timeout.saturating_add(1));
        let outcome = shutdown.await;
        assert_eq!(outcome.issued, 0);
        assert_eq!(
            outcome.terminals.total(),
            0,
            "timeout/stream loss cannot manufacture settlement"
        );
    }

    /// Refuses the `AdaptiveSustain` cutoff for one worker group and delivers
    /// every other command, recording which groups the cutoff was offered to.
    struct SustainRefusedByGroup {
        refused: u32,
        offered: Rc<RefCell<Vec<u32>>>,
    }

    #[async_trait::async_trait(?Send)]
    impl CreditCommandSink for SustainRefusedByGroup {
        fn send_cursor(
            &mut self,
            command: super::super::protocol::RoutedCreditCommand,
        ) -> super::super::transport::CreditSend {
            let group = command.worker_group_id;
            let is_sustain = matches!(
                command.command,
                ControllerCreditCommand::AdaptiveSustain { .. }
            );
            if is_sustain {
                self.offered.borrow_mut().push(group);
            }
            let refuse = is_sustain && group == self.refused;
            Box::pin(async move {
                if refuse {
                    Err(CreditTransportError::Io("sustain cutoff refused".into()))
                } else {
                    Ok(())
                }
            })
        }
    }

    /// Accepted native contract (e): the distributed sustain cutoff is BEST
    /// EFFORT. A group whose transport refuses it costs that group's first
    /// sustain window some measurement purity (it may count requests that
    /// started before the boundary; logged, not fatal), and must neither fail
    /// the run nor stop the cutoff reaching the remaining groups. The Python
    /// oracle compares `credit.issued_at_ns` against the boundary in the one
    /// timing-manager process, so it has no analogous missed-cutoff state.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_refused_adaptive_sustain_cutoff_is_best_effort_and_reaches_the_other_groups() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let offered = Rc::new(RefCell::new(Vec::new()));
        let mut dispatcher = ControllerCreditDispatcher::new(
            ControllerCreditRouter::new(2, clock.clone()),
            SustainRefusedByGroup {
                refused: 0,
                offered: offered.clone(),
            },
        );
        for group in 0..2 {
            dispatcher.apply_event(&connected(group, 1)).unwrap();
        }
        let mut issuer =
            ControllerCreditIssuer::new(dispatcher, CorpusConversationCursor::uniform(1, 1), clock);
        let mut events = ClosedSubmissionEvents;
        issuer
            .broadcast_adaptive_sustain(&mut events, 0)
            .await
            .expect("a refused sustain cutoff is a warning, not a run failure");
        assert_eq!(
            *offered.borrow(),
            vec![0, 1],
            "the cutoff is offered to every registered group even after one refusal"
        );
    }

    /// Every credit one test's worker groups were handed, in arrival order,
    /// with the group that received it.
    type DispatchLog = Rc<RefCell<Vec<(u32, CreditDispatch)>>>;

    /// How a test's worker group answers the credits it is handed.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Answer {
        /// Return every credit immediately with this kind.
        Return(CreditReturnKind),
        /// Refuse every credit before issuing it: `Failed` with no completion
        /// evidence and no parked continuation, as a worker that cannot
        /// materialize the turn reports it.
        RefuseBeforeIssue,
        /// Return a successful non-final turn whose conversation ends on truncation.
        Truncated,
        /// Return every credit normally and end its conversation on truncation.
        ReturnOnTruncation,
        /// Record every credit and never answer, so the controller's own
        /// admission policy is the only thing bounding the run.
        Hold,
        /// Report a first token for every credit and then hold it, which is the
        /// shape a prefill gate has to distinguish from a terminal: the credit
        /// is still in flight and still counts against `concurrency`, but it no
        /// longer occupies a prefill slot.
        FirstTokenThenHold,
    }

    /// A worker group that participates on the real codec but executes nothing.
    ///
    /// It decodes each command from wire bytes and seals its terminal back the
    /// same way, which is everything this task's half of the protocol owns.
    /// What it does not do is build or dispatch a request body — that is the
    /// worker-group execution mode this task does not deliver.
    async fn scripted_worker_group(
        worker_group_id: u32,
        lane: LoopbackWorkerGroupCredits,
        answer: Answer,
        log: DispatchLog,
    ) {
        scripted_worker_group_with_resume(worker_group_id, lane, answer, log, None).await;
    }

    /// A scripted worker that can additionally report itself dispatchable after
    /// the test releases a gate following its returned first turn.
    async fn scripted_worker_group_with_resume(
        worker_group_id: u32,
        mut lane: LoopbackWorkerGroupCredits,
        answer: Answer,
        log: DispatchLog,
        resume_after_first_turn: Option<Rc<tokio::sync::Notify>>,
    ) {
        if lane
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(worker_group_id),
                worker_slots: 2,
                at: Tick(0),
            })
            .await
            .is_err()
        {
            return;
        }

        let mut sequence = 1_u64;
        let mut resume_pending: Option<Rc<tokio::sync::Notify>> = None;
        loop {
            let frame = if let Some(resume) = resume_pending.clone() {
                tokio::select! {
                    biased;
                    // Keep observing the command lane while restoration is
                    // gated. An erroneous early dispatch must reach the log
                    // instead of hiding in loopback capacity until resume.
                    frame = WorkerGroupCreditClient::recv(&mut lane) => frame,
                    () = resume.notified() => {
                        resume_pending = None;
                        let event = WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::Dispatchable {
                                worker: worker_group_worker_id(worker_group_id),
                                dispatchable: true,
                                at: Tick(0),
                            },
                        );
                        sequence += 1;
                        if lane.send(&event.event).await.is_err() {
                            return;
                        }
                        continue;
                    }
                }
            } else {
                WorkerGroupCreditClient::recv(&mut lane).await
            };
            let Ok(Some(frame)) = frame else {
                return;
            };
            match &frame.command {
                ControllerCreditCommand::Credit(dispatch) => {
                    log.borrow_mut()
                        .push((worker_group_id, dispatch.as_ref().clone()));
                    // A gated group starts draining while its first turn is in
                    // flight, so that turn's continuation is released while
                    // its sticky owner cannot accept work.
                    if dispatch.turn_index == 0 && resume_after_first_turn.is_some() {
                        let draining = WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::Dispatchable {
                                worker: worker_group_worker_id(worker_group_id),
                                dispatchable: false,
                                at: Tick(0),
                            },
                        );
                        sequence += 1;
                        if lane.send(&draining.event).await.is_err() {
                            return;
                        }
                    }
                    let event = match answer {
                        Answer::Hold => continue,
                        Answer::Return(kind) => WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                worker: worker_group_worker_id(worker_group_id),
                                credit: dispatch.credit,
                                kind,
                                at: Tick(0),
                                context_overflow: false,
                                end_conversation_on_truncation: false,
                                completion_error:
                                    aiperf_workloads::routing::events::CompletionEvidence::Unknown,
                            }),
                        ),
                        Answer::RefuseBeforeIssue => WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                worker: worker_group_worker_id(worker_group_id),
                                credit: dispatch.credit,
                                kind: CreditReturnKind::Failed,
                                at: Tick(0),
                                context_overflow: false,
                                end_conversation_on_truncation: false,
                                completion_error:
                                    aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                            }),
                        ),
                        Answer::ReturnOnTruncation => WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                worker: worker_group_worker_id(worker_group_id),
                                credit: dispatch.credit,
                                kind: CreditReturnKind::Normal,
                                at: Tick(0),
                                context_overflow: false,
                                end_conversation_on_truncation: true,
                                completion_error:
                                    aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                            }),
                        ),
                        Answer::Truncated => WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                worker: worker_group_worker_id(worker_group_id),
                                credit: dispatch.credit,
                                kind: CreditReturnKind::Normal,
                                at: Tick(0),
                                context_overflow: false,
                                end_conversation_on_truncation: true,
                                completion_error:
                                    aiperf_workloads::routing::events::CompletionEvidence::Absent,
                            }),
                        ),
                        Answer::FirstTokenThenHold => WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::FirstToken(
                                aiperf_workloads::routing::events::CreditHeartbeatEvent {
                                    worker: worker_group_worker_id(worker_group_id),
                                    credit: dispatch.credit,
                                    at: Tick(0),
                                },
                            ),
                        ),
                    };
                    sequence += 1;
                    if lane.send(&event.event).await.is_err() {
                        return;
                    }
                    if dispatch.turn_index == 0 {
                        resume_pending = resume_after_first_turn.clone();
                    }
                }
                ControllerCreditCommand::Shutdown { .. } => return,
                _ => {}
            }
        }
    }

    /// A phase whose admission is decided entirely by an adaptive controller.
    ///
    /// The SLA is a p95 request latency of 100 ms; the fixed-percent step is
    /// deliberately large enough that one passing window produces a raise that
    /// is unambiguous in the dispatch log rather than a rounding artefact.
    fn adaptive_concurrency_phase(minimum: f64, maximum: f64) -> IssuerPhase {
        IssuerPhase {
            full_pass: None,
            requests: Some(10_000),
            // The authored cap the adaptive controller replaces. Set high and
            // deliberately different from the adaptive bounds, so a test that
            // observed this value instead of the controller's would fail.
            concurrency: Some(9_999),
            adaptive: Some(AdaptiveRunConfig {
                control_variable: AdaptiveControlVariable::Concurrency,
                minimum,
                maximum,
                assessment_period_ns: 1_000_000_000,
                sustain_duration_ns: 1_000_000_000,
                min_completed_requests: 1,
                sla_filters: vec![
                    aiperf_workloads::adaptive::SlaFilter::new(
                        "request_latency",
                        aiperf_workloads::adaptive::SlaStat::P95,
                        aiperf_workloads::adaptive::SlaOp::Le,
                        // Milliseconds: `aiperf_workloads::adaptive::sla` converts
                        // every nanosecond latency sample before comparing.
                        100.0,
                    )
                    .expect("a valid SLA filter"),
                ],
                step: aiperf_workloads::adaptive::AdaptiveStepConfig::FixedPercent {
                    percent: 100.0,
                },
                artifact_dir: tempfile::tempdir().expect("a temp artifact dir").keep(),
                correlation: aiperf_workloads::adaptive::CorrelationContext {
                    phase_id: "profiling".to_owned(),
                    ..Default::default()
                },
            }),
            ..IssuerPhase::default()
        }
    }

    /// Explicit coordinates and classification without any host time source.
    struct CorrelationClock {
        now: Cell<i64>,
        is_virtual: bool,
    }

    impl Clock for CorrelationClock {
        fn now_ns(&self) -> i64 {
            self.now.get()
        }

        fn sleep(self: Rc<Self>, _duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            Box::pin(std::future::pending())
        }

        fn is_virtual(&self) -> bool {
            self.is_virtual
        }

        fn capture_utc_anchor(
            &self,
            _authored_utc_epoch_ns: Option<i64>,
            _max_uncertainty_ns: i64,
        ) -> Result<UtcMonotonicAnchor, aiperf_core::clock::ClockAnchorError> {
            panic!("issuer phases and adaptive builders must reuse the supplied run anchor")
        }

        fn drive(
            self: Rc<Self>,
            body: Pin<Box<dyn Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    /// Exercise issuer -> phase actuators -> shared builder -> raw artifacts.
    /// Empty request budgets isolate timestamp plumbing from worker scheduling;
    /// every phase still starts and finalizes its real adaptive controller.
    async fn assert_issuer_artifact_origins(anchor: Option<UtcMonotonicAnchor>, is_virtual: bool) {
        let clock = Rc::new(CorrelationClock {
            now: Cell::new(0),
            is_virtual,
        });
        let (transport, _workers) = LoopbackCreditTransport::pair(1);
        let (sink, mut source) = transport.split();
        let router = ControllerCreditRouter::new(1, clock.clone()).with_utc_anchor(anchor);
        let dispatcher = ControllerCreditDispatcher::new(router, sink);
        let mut issuer = ControllerCreditIssuer::new(
            dispatcher,
            CorpusConversationCursor::uniform(1, 1),
            clock.clone(),
        )
        .with_utc_anchor(anchor);
        for (phase_index, now_ns) in [5_000_000_123, 9_000_000_321].into_iter().enumerate() {
            clock.now.set(now_ns);
            let directory = tempfile::tempdir().unwrap();
            let mut phase = adaptive_concurrency_phase(1.0, 2.0);
            phase.requests = Some(0);
            let config = phase.adaptive.as_mut().unwrap();
            config.artifact_dir = directory.path().to_owned();
            config.correlation.phase_index = Some(phase_index);
            // A different timeline must not replace the issuing process's
            // anchor, including when that process has no UTC pairing at all.
            config.correlation.runtime_origin_ns = Some(123);
            config.correlation.wall_clock_origin_ns = Some(900_000_000);
            issuer
                .run_phase(&mut source, phase_index as u32, &phase)
                .await
                .unwrap();
            let raw = std::fs::read_to_string(directory.path().join("adaptive_scale_events.jsonl"))
                .unwrap();
            let expected_utc = if is_virtual {
                None
            } else {
                anchor.map(|anchor| anchor.utc_ns_at(now_ns).unwrap())
            };
            let events: Vec<serde_json::Value> = raw
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert!(
                !events.is_empty(),
                "phase {phase_index} must emit real artifacts"
            );
            for event in events {
                assert_eq!(event["phase_index"], phase_index);
                let expected_ns = expected_utc.unwrap_or(now_ns);
                assert_eq!(event["timestamp_ns"].as_i64(), Some(expected_ns), "{event}");
                assert_eq!(event["timestamp"].as_i64(), Some(expected_ns), "{event}");
                assert_eq!(
                    event["timestamp_utc"].is_string(),
                    expected_utc.is_some(),
                    "{event}"
                );
                if expected_utc.is_none() {
                    assert!(event.get("timestamp_utc").unwrap().is_null(), "{event}");
                }
            }
            let summary: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(directory.path().join("adaptive_scale_summary.json"))
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(summary["phase_index"], phase_index);
            assert!(summary.get("sustain_started_at").unwrap().is_null());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn adaptive_artifacts_reuse_each_issuers_exact_anchor_across_phases() {
        tokio::task::LocalSet::new()
            .run_until(async {
                for (utc_ns, monotonic_ns) in [
                    (1_700_000_000_000_000_000, 7_000),
                    (1_800_000_000_000_000_000, 9_000_000),
                ] {
                    let anchor = UtcMonotonicAnchor::new(utc_ns, monotonic_ns, 0).unwrap();
                    assert_issuer_artifact_origins(Some(anchor), false).await;
                }
            })
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn unanchored_issuer_adaptive_artifacts_keep_integer_runtime_and_null_utc() {
        tokio::task::LocalSet::new()
            .run_until(assert_issuer_artifact_origins(None, false))
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn virtual_issuer_adaptive_artifacts_discard_even_a_supplied_utc_anchor() {
        let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 7_000, 0).unwrap();
        tokio::task::LocalSet::new()
            .run_until(assert_issuer_artifact_origins(Some(anchor), true))
            .await;
    }

    /// One window report carrying `count` completions at a fixed latency.
    fn window_frame(
        worker_group_id: u32,
        sequence: u64,
        phase: u32,
        count: usize,
        latency_ns: i64,
    ) -> WorkerGroupCreditFrame {
        WorkerGroupCreditFrame::new(
            worker_group_id,
            sequence,
            WorkerGroupCreditEvent::AdaptiveWindow(Box::new(
                super::super::protocol::AdaptiveWindowReport {
                    worker: worker_group_worker_id(worker_group_id),
                    phase,
                    successful_requests: vec![
                        super::super::protocol::AdaptiveRequestSample {
                            request_latency_ns: latency_ns,
                            ttft_ns: Some(latency_ns / 2),
                            inter_token_latency_ns: None,
                            output_sequence_length: Some(8),
                        };
                        count
                    ],
                    errors: 0,
                    cancelled: 0,
                    start_ns: 0,
                    end_ns: 1_000_000_000,
                },
            )),
        )
    }

    /// The whole loop, closed across the wire on an exact virtual clock: the
    /// controller admits at the authored adaptive *minimum*, a window this
    /// worker group reports raises that cap, and credits the issuer could not
    /// otherwise have placed appear on the lane. A second, slow window then
    /// fails the SLA and the sustain cutoff reaches the group that holds the
    /// request timestamps it filters on.
    ///
    /// Every credit is held, never returned, so the *only* thing that can move
    /// the dispatch count is an admission decision — not a completion freeing a
    /// slot.
    #[tokio::test(start_paused = true)]
    async fn a_reported_window_retargets_the_controllers_own_admission() {
        const MINIMUM: usize = 2;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, mut ends) = controller_on(
                    1,
                    CorpusConversationCursor::uniform(10_000, 1),
                    clock.clone(),
                );
                let (mut commands, mut events) = ends.remove(0).split();
                events
                    .send(&WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(0),
                        worker_slots: 8,
                        at: Tick(0),
                    })
                    .await
                    .expect("reports its lane up");
                issuer
                    .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                // The worker group's inbound half: log every credit, hold it,
                // and record the sustain cutoff when it arrives.
                let sustained = Rc::new(Cell::new(false));
                let drain_log = log.clone();
                let drain_sustained = sustained.clone();
                tokio::task::spawn_local(async move {
                    while let Ok(Some(frame)) = WorkerGroupCommandStream::recv(&mut commands).await
                    {
                        match &frame.command {
                            ControllerCreditCommand::Credit(dispatch) => {
                                drain_log.borrow_mut().push((0, dispatch.as_ref().clone()));
                            }
                            ControllerCreditCommand::AdaptiveSustain { .. } => {
                                drain_sustained.set(true);
                            }
                            ControllerCreditCommand::Shutdown { .. } => return,
                            _ => {}
                        }
                    }
                });

                let phase = adaptive_concurrency_phase(MINIMUM as f64, 64.0);
                let issue = tokio::task::spawn_local(async move {
                    let result = issuer.run_phase(&mut source, 0, &phase).await;
                    (result, issuer)
                });
                settle().await;
                assert_eq!(
                    log.borrow().len(),
                    MINIMUM,
                    "the controller must start at the authored adaptive minimum, not at the \
                     authored concurrency cap"
                );

                // A fast window: 100 completions at 10 ms, comfortably inside a
                // 100 ms p95 SLA.
                events
                    .send(&window_frame(0, 1, 0, 100, 10_000_000).event)
                    .await
                    .expect("reports a window");
                settle().await;
                assert_eq!(
                    log.borrow().len(),
                    MINIMUM,
                    "a window that has arrived but not yet been assessed must change nothing"
                );
                clock.advance_to(1_000_000_000);
                settle().await;
                let after_raise = log.borrow().len();
                assert!(
                    after_raise > MINIMUM,
                    "a passing window must raise the controller's own concurrency cap and admit \
                     credits it was parked against; dispatched {after_raise}, still at the \
                     minimum of {MINIMUM}"
                );

                // A slow window at the raised value: 100 completions at 5 s,
                // far outside the SLA, which is what ends discovery.
                events
                    .send(&window_frame(0, 2, 0, 100, 5_000_000_000).event)
                    .await
                    .expect("reports a window");
                // Settled before the clock moves, for the same reason as above:
                // the assessment is what the clock releases, and it must see a
                // window the issue loop has already folded.
                settle().await;
                clock.advance_to(2_000_000_000);
                settle().await;
                assert!(
                    sustained.get(),
                    "a failing window must enter sustain, and the cutoff must reach the worker \
                     group that holds the request start timestamps it filters on"
                );
                assert_eq!(
                    log.borrow().len(),
                    after_raise,
                    "a failing window must not admit further credits"
                );
                issue.abort();
            })
            .await;
    }

    /// A report stamped with another phase must not steer this one. Without the
    /// phase gate a report still in flight across a boundary would be folded
    /// into the next phase's first window and decide its control value from
    /// measurements of a different load.
    #[tokio::test(start_paused = true)]
    async fn a_window_report_from_another_phase_is_not_assessed() {
        const MINIMUM: usize = 2;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, mut ends) = controller_on(
                    1,
                    CorpusConversationCursor::uniform(10_000, 1),
                    clock.clone(),
                );
                let (mut commands, mut events) = ends.remove(0).split();
                events
                    .send(&WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(0),
                        worker_slots: 8,
                        at: Tick(0),
                    })
                    .await
                    .expect("reports its lane up");
                issuer
                    .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");
                let drain_log = log.clone();
                tokio::task::spawn_local(async move {
                    while let Ok(Some(frame)) = WorkerGroupCommandStream::recv(&mut commands).await
                    {
                        if let ControllerCreditCommand::Credit(dispatch) = &frame.command {
                            drain_log.borrow_mut().push((0, dispatch.as_ref().clone()));
                        }
                    }
                });

                let phase = adaptive_concurrency_phase(MINIMUM as f64, 64.0);
                let issue = tokio::task::spawn_local(async move {
                    let _ = issuer.run_phase(&mut source, 0, &phase).await;
                });
                settle().await;
                // The same window that raised the cap in the test above, but
                // stamped with phase 1 while phase 0 is running.
                events
                    .send(&window_frame(0, 1, 1, 100, 10_000_000).event)
                    .await
                    .expect("reports a window");
                clock.advance_to(1_000_000_000);
                settle().await;
                assert_eq!(
                    log.borrow().len(),
                    MINIMUM,
                    "a report from another phase must leave this phase's admission untouched"
                );
                issue.abort();
            })
            .await;
    }

    /// A window report from a worker group that never registered at all must
    /// not retarget admission: `require_registered` would refuse this frame
    /// on the router side, and the issuer's own fold must agree, not fold it
    /// first and let the router's rejection arrive too late to matter.
    #[tokio::test(start_paused = true)]
    async fn a_window_report_from_an_unregistered_worker_group_is_not_assessed() {
        const MINIMUM: usize = 2;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                // Two topology slots, but only group 0 ever registers -- group
                // 1 stays permanently unregistered for this test.
                let (mut issuer, mut source, mut ends) = controller_on(
                    2,
                    CorpusConversationCursor::uniform(10_000, 1),
                    clock.clone(),
                );
                let (mut commands, mut events) = ends.remove(0).split();
                let mut unregistered = ends.remove(0);
                events
                    .send(&WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(0),
                        worker_slots: 8,
                        at: Tick(0),
                    })
                    .await
                    .expect("reports its lane up");
                issuer
                    .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("group 0 registers");
                let drain_log = log.clone();
                tokio::task::spawn_local(async move {
                    while let Ok(Some(frame)) = WorkerGroupCommandStream::recv(&mut commands).await
                    {
                        if let ControllerCreditCommand::Credit(dispatch) = &frame.command {
                            drain_log.borrow_mut().push((0, dispatch.as_ref().clone()));
                        }
                    }
                });

                let phase = adaptive_concurrency_phase(MINIMUM as f64, 64.0);
                let issue = tokio::task::spawn_local(async move {
                    let _ = issuer.run_phase(&mut source, 0, &phase).await;
                });
                settle().await;
                // Group 1 has a lane but never reported Connected to the router.
                unregistered
                    .send(&window_frame(1, 0, 0, 1, 10_000_000).event)
                    .await
                    .expect("reports a window");
                clock.advance_to(1_000_000_000);
                settle().await;
                assert_eq!(
                    log.borrow().len(),
                    MINIMUM,
                    "a window from an unregistered sender must leave admission at its \
                     authored minimum"
                );
                issue.abort();
            })
            .await;
    }

    /// The adaptive configuration [`adaptive_concurrency_phase`] uses, retargeted
    /// at another control variable.
    fn adaptive_config(
        control_variable: AdaptiveControlVariable,
        minimum: f64,
        maximum: f64,
    ) -> AdaptiveRunConfig {
        let mut config = adaptive_concurrency_phase(minimum, maximum)
            .adaptive
            .expect("the fixture authors an adaptive controller");
        config.control_variable = control_variable;
        config
    }

    /// Push one window's worth of fast completions straight into the phase's
    /// inbox and assess it, bypassing the wire.
    ///
    /// The wire itself is covered end to end above; what these two cases are
    /// about is the *actuator* each control variable turns, so they drive the
    /// controller directly rather than re-staging a whole issue loop.
    fn assess_a_passing_window(adaptive: &PhaseAdaptive, clock: &Rc<aiperf_core::clock::SimClock>) {
        adaptive
            .inbox
            .borrow_mut()
            .completed
            .extend(std::iter::repeat_n(
                RequestSample {
                    request_latency_ns: 10_000_000,
                    ttft_ns: Some(5_000_000),
                    inter_token_latency_ns: None,
                    output_sequence_length: Some(8),
                },
                100,
            ));
        clock.advance_to(clock.now_ns() + 1_000_000_000);
        adaptive.scale.assess_once().expect("the window assesses");
    }

    /// The controller-owned issuer runs the one adaptive controller for every
    /// worker group, so each assessed window publishes from here as a reliable
    /// `adaptive_window` event on the controller's stdout channel.
    #[tokio::test(start_paused = true)]
    async fn the_controller_publishes_each_adaptive_window_live() {
        #[derive(Clone, Default)]
        struct Frames(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Frames {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let frames = Frames::default();
        let (events, join) = crate::kernel::event_writer::spawn(
            frames.clone(),
            aiperf_core::clock::SimClock::new(),
            crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
        );
        let live = crate::phase::execute::adaptive_live::AdaptiveLivePublisher::new(
            events.clone(),
            std::sync::Arc::new(crate::kernel::event_writer::Sequencer::new()),
            "bm-dist",
        );
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let phase = IssuerPhase {
                    full_pass: None,
                    requests: Some(1_000),
                    concurrency: Some(500),
                    adaptive: Some(adaptive_config(
                        AdaptiveControlVariable::Concurrency,
                        2.0,
                        64.0,
                    )),
                    ..IssuerPhase::default()
                };
                let clock_handle: Rc<dyn Clock> = clock.clone();
                let actuators =
                    PhaseActuators::start(&phase, &clock_handle, None, None, None, Some(&live))
                        .expect("the phase's actuators start");
                let adaptive = actuators.adaptive.as_ref().expect("an adaptive controller");
                assess_a_passing_window(adaptive, &clock);
                adaptive.assessment.abort();
            })
            .await;
        drop(live);
        drop(events);
        join.join().unwrap();
        let raw = frames.0.lock().unwrap();
        let windows: Vec<serde_json::Value> = std::str::from_utf8(&raw)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .filter(|frame| frame["event"] == "adaptive_window")
            .collect();
        assert_eq!(windows.len(), 1, "one window, one event");
        let window = &windows[0];
        assert_eq!(window["benchmark_id"], "bm-dist");
        assert_eq!(window["control_variable"], "concurrency");
        assert_eq!(window["control_value"], 2.0);
        assert_eq!(window["verdict"], "pass");
        assert_eq!(window["completed"], 100);
        assert!(window["next_control_value"].as_f64().expect("a step up") > 2.0);
    }

    /// An adaptive `request_rate` controller turns the pacer's own generator —
    /// the same handle a `rate_ramp` retargets — so the phase's arrival process
    /// changes rather than its admission cap.
    #[tokio::test(start_paused = true)]
    async fn an_adaptive_request_rate_controller_retargets_the_pacers_generator() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let phase = IssuerPhase {
                    full_pass: None,
                    requests: Some(1_000),
                    rate_per_sec: Some(4.0),
                    arrival: ArrivalShape {
                        pattern: ArrivalPattern::Poisson,
                        smoothness: None,
                        rng_root: RngRoot::new(Some(7)),
                    },
                    adaptive: Some(adaptive_config(
                        AdaptiveControlVariable::RequestRate,
                        2.0,
                        64.0,
                    )),
                    ..IssuerPhase::default()
                };
                let pacer = PhasePacer::for_phase(&phase).unwrap();
                let intervals = pacer
                    .intervals()
                    .expect("an adaptive request_rate phase must pace against a live generator");
                let clock_handle: Rc<dyn Clock> = clock.clone();
                let actuators = PhaseActuators::start(
                    &phase,
                    &clock_handle,
                    None,
                    Some(intervals.clone()),
                    None,
                    None,
                )
                .expect("the phase's actuators start");
                let adaptive = actuators.adaptive.as_ref().expect("an adaptive controller");
                assert_eq!(
                    intervals.borrow().rate(),
                    2.0,
                    "the controller must start the arrival rate at the authored adaptive minimum, \
                     not at the authored phase rate"
                );
                assess_a_passing_window(adaptive, &clock);
                assert!(
                    intervals.borrow().rate() > 2.0,
                    "a passing window must raise the arrival rate; it stayed at {}",
                    intervals.borrow().rate()
                );
            })
            .await;
    }

    /// An adaptive `prefill_concurrency` controller turns the prefill cap and
    /// leaves the session cap alone — the two are distinct cells, and writing
    /// the wrong one would silently gate the whole phase instead of its prefill
    /// window.
    #[tokio::test(start_paused = true)]
    async fn an_adaptive_prefill_controller_retargets_only_the_prefill_cap() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let phase = IssuerPhase {
                    full_pass: None,
                    requests: Some(1_000),
                    concurrency: Some(500),
                    prefill_concurrency: Some(500),
                    adaptive: Some(adaptive_config(
                        AdaptiveControlVariable::PrefillConcurrency,
                        2.0,
                        64.0,
                    )),
                    ..IssuerPhase::default()
                };
                let clock_handle: Rc<dyn Clock> = clock.clone();
                let actuators =
                    PhaseActuators::start(&phase, &clock_handle, None, None, None, None)
                        .expect("the phase's actuators start");
                let adaptive = actuators.adaptive.as_ref().expect("an adaptive controller");
                assert_eq!(actuators.prefill_concurrency.get(), Some(2));
                assert_eq!(
                    actuators.concurrency.get(),
                    Some(500),
                    "the session cap is not this controller's to move"
                );
                assess_a_passing_window(adaptive, &clock);
                assert!(
                    actuators.prefill_concurrency.get().expect("a prefill cap") > 2,
                    "a passing window must raise the prefill cap"
                );
                assert_eq!(
                    actuators.concurrency.get(),
                    Some(500),
                    "a prefill decision must not move the session cap"
                );
            })
            .await;
    }

    /// Let every spawned local task reach its next park.
    ///
    /// The path under test crosses four of them — the lane, the drain task, the
    /// assessment loop, and the issue loop — so a single `yield_now` observes a
    /// half-applied decision. This is bounded and virtual: the clock never
    /// advances here, so it cannot hide a missing wake-up behind real time.
    async fn settle() {
        for _ in 0..32 {
            tokio::task::yield_now().await;
        }
    }

    /// A worker group that reports its lane up and then goes silent: alive on
    /// the socket, dead to work. It drains commands so the controller's bounded
    /// lane never backpressures, which is what makes the silence a *liveness*
    /// failure rather than a transport one.
    async fn silent_worker_group(worker_group_id: u32, mut lane: LoopbackWorkerGroupCredits) {
        if lane
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(worker_group_id),
                worker_slots: 1,
                at: Tick(0),
            })
            .await
            .is_err()
        {
            return;
        }
        while let Ok(Some(_)) = WorkerGroupCreditClient::recv(&mut lane).await {}
    }

    /// A worker group that answers every credit immediately AND streams
    /// unsolicited `Pong`s every `heartbeat_ns` of injected-clock time, so the
    /// controller's inbound lane never idles for a full liveness sweep
    /// interval while the group is alive.
    ///
    /// This is the busy-lane shape the sweep's periodicity must survive: an
    /// idle-gated sweep would have every arriving frame cancel its freshly
    /// rebuilt sleep before it could fire, so a lane this busy would starve
    /// the sweep for the run's whole budget-drain time.
    async fn busy_worker_group(
        worker_group_id: u32,
        mut lane: LoopbackWorkerGroupCredits,
        clock: Rc<dyn Clock>,
        heartbeat_ns: i64,
        log: DispatchLog,
        pongs: Rc<Cell<u64>>,
    ) {
        if lane
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(worker_group_id),
                worker_slots: 2,
                at: Tick(0),
            })
            .await
            .is_err()
        {
            return;
        }

        let mut sequence = 1_u64;
        loop {
            let beat = clock.clone().sleep(heartbeat_ns);
            tokio::select! {
                biased;
                frame = WorkerGroupCreditClient::recv(&mut lane) => {
                    match frame {
                        Ok(Some(frame)) => match &frame.command {
                            ControllerCreditCommand::Credit(dispatch) => {
                                log.borrow_mut()
                                    .push((worker_group_id, dispatch.as_ref().clone()));
                                let event = WorkerGroupCreditFrame::new(
                                    worker_group_id,
                                    sequence,
                                    WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                        worker: worker_group_worker_id(worker_group_id),
                                        credit: dispatch.credit,
                                        kind: CreditReturnKind::Normal,
                                        at: Tick(0),
                                        context_overflow: false,
                                        completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                                        end_conversation_on_truncation: false,
                                    }),
                                );
                                sequence += 1;
                                if lane.send(&event.event).await.is_err() {
                                    return;
                                }
                            }
                            ControllerCreditCommand::Shutdown { .. } => return,
                            _ => {}
                        },
                        // The lane is gone; the run is over.
                        _ => return,
                    }
                }
                () = beat => {
                    let pong = WorkerGroupCreditFrame::new(
                        worker_group_id,
                        sequence,
                        WorkerGroupCreditEvent::Pong {
                            worker: worker_group_worker_id(worker_group_id),
                            ping_at: Tick(0),
                            at: Tick(0),
                        },
                    );
                    sequence += 1;
                    if lane.send(&pong.event).await.is_err() {
                        return;
                    }
                    pongs.set(pongs.get() + 1);
                }
            }
        }
    }

    #[test]
    fn graph_final_window_sample_overflow_fails_without_partial_fold() {
        let (mut issuer, _source, _ends) = controller_on(
            1,
            CorpusConversationCursor::uniform(1, 1),
            crate::distributed::frozen_clock::FrozenClock::new(),
        );
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(0),
                    worker_slots: 1,
                    at: Tick(0),
                },
            ))
            .unwrap();
        let inbox = Rc::new(RefCell::new(WindowInbox::default()));
        let folded = Rc::new(Cell::new(0));
        issuer.adaptive_windows = Some((0, inbox.clone(), folded.clone()));
        let frame_samples = super::super::protocol::MAX_ADAPTIVE_WINDOW_SAMPLES;
        for sequence in 1..=64 {
            issuer
                .apply_event(&window_frame(0, sequence, 0, frame_samples, 1_000))
                .unwrap();
        }
        assert_eq!(
            inbox.borrow().completed.len(),
            MAX_ADAPTIVE_WINDOW_INBOX_SAMPLES
        );
        let mut overflow = window_frame(0, 65, 0, 1, 1_000);
        if let WorkerGroupCreditEvent::AdaptiveWindow(report) = &mut overflow.event {
            report.errors = 3;
            report.cancelled = 2;
        }
        let error = issuer.apply_event(&overflow).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("adaptive_window_sample_capacity_exceeded")
        );
        assert_eq!(
            inbox.borrow().completed.len(),
            MAX_ADAPTIVE_WINDOW_INBOX_SAMPLES
        );
        assert_eq!(inbox.borrow().errors, 0);
        assert_eq!(inbox.borrow().cancelled, 0);
        assert_eq!(folded.get(), MAX_ADAPTIVE_WINDOW_INBOX_SAMPLES as u64);
    }

    type TestIssuer = ControllerCreditIssuer<LoopbackCommandSink, CorpusConversationCursor>;

    /// A spawned run's result plus the returned issuer, handed back through a
    /// shared cell so the driving test can observe virtual time and shared
    /// counters while the run is still in flight.
    type RunCompletion =
        Rc<RefCell<Option<(Result<IssuerOutcome, CreditIssuerError>, TestIssuer)>>>;

    /// A registered controller over `worker_group_count` split loopback lanes.
    fn controller(
        worker_group_count: u32,
        cursor: CorpusConversationCursor,
    ) -> (
        TestIssuer,
        LoopbackEventSource,
        Vec<LoopbackWorkerGroupCredits>,
    ) {
        controller_on(worker_group_count, cursor, NonvirtualPausedClock::new())
    }

    /// The same controller over an injected clock, so a pacing test can observe
    /// exact virtual dispatch times instead of asserting a one-sided wall-clock
    /// floor.
    fn controller_on(
        worker_group_count: u32,
        cursor: CorpusConversationCursor,
        clock: Rc<dyn Clock>,
    ) -> (
        TestIssuer,
        LoopbackEventSource,
        Vec<LoopbackWorkerGroupCredits>,
    ) {
        let (transport, ends) = LoopbackCreditTransport::pair(worker_group_count);
        let (sink, source) = transport.split();
        let router = ControllerCreditRouter::new(worker_group_count, clock.clone());
        let dispatcher = ControllerCreditDispatcher::new(router, sink);
        (
            ControllerCreditIssuer::new(dispatcher, cursor, clock),
            source,
            ends,
        )
    }

    #[tokio::test(start_paused = true)]
    async fn seamless_two_group_credits_overlap_with_execution_identity_and_one_boundary() {
        tokio::task::LocalSet::new().run_until(async {
            let (mut issuer, mut source, ends) = controller(2, CorpusConversationCursor::uniform(32, 1));
            let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
            let boundaries = Rc::new(RefCell::new(Vec::new()));
            let overlaps = Rc::new(Cell::new(0));
            let mut workers = Vec::new();
            for (group, mut lane) in ends.into_iter().enumerate() {
                let group = group as u32;
                let log = log.clone();
                let boundaries = boundaries.clone();
                let overlaps = overlaps.clone();
                workers.push(tokio::task::spawn_local(async move {
                    lane.send(&WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(group), worker_slots: 32, at: Tick(0),
                    }).await.unwrap();
                    let mut held = Vec::new();
                    while let Some(frame) = WorkerGroupCreditClient::recv(&mut lane).await.unwrap() {
                        match frame.command {
                            ControllerCreditCommand::Credit(dispatch) => {
                                log.borrow_mut().push((group, (*dispatch).clone()));
                                if dispatch.execution_phase == 0 {
                                    held.push(dispatch.credit);
                                    continue;
                                }
                                if !held.is_empty() { overlaps.set(overlaps.get() + 1); }
                                held.push(dispatch.credit);
                                for credit in held.drain(..) {
                                    lane.send(&WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                        worker: worker_group_worker_id(group), credit,
                                        kind: CreditReturnKind::Normal, at: Tick(0),
                                        context_overflow: false, end_conversation_on_truncation: false,
                                        completion_error: aiperf_workloads::routing::events::CompletionEvidence::Absent,
                                    })).await.unwrap();
                                }
                            }
                            ControllerCreditCommand::PhaseComplete { phase } => {
                                boundaries.borrow_mut().push((group, phase));
                                if phase == 1 { break; }
                            }
                            _ => {}
                        }
                    }
                }));
            }
            issuer.await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS).await.unwrap();
            let phase = IssuerPhase {
                requests: Some(8), concurrency: Some(32), profiling: true,
                arrival: ArrivalShape { rng_root: RngRoot::new(Some(42)), ..ArrivalShape::default() },
                ..IssuerPhase::default()
            };
            let phases = [IssuerPhase { seamless_to_next: true, ..phase.clone() }, phase];
            let clock = issuer.clock.clone();
            let outcome = tokio::select! {
                result = issuer.run(&mut source, &phases) => result.unwrap(),
                () = clock.sleep(REGISTRATION_DEADLINE_NS) => panic!("seamless controller did not hand off and drain on the injected clock"),
            };
            for worker in workers { worker.await.unwrap(); }
            assert_eq!(overlaps.get(), 2, "both groups received successor work before returning predecessor work");
            assert_eq!(outcome.issued, 16);
            assert_eq!(outcome.terminals.normal, 16);
            assert_eq!(issuer.in_flight(), 0);
            let mut boundaries = boundaries.borrow().clone();
            boundaries.sort_unstable();
            assert_eq!(boundaries, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
            let mut records = log.borrow().clone();
            records.sort_by_key(|(_, credit)| credit.dispatch_ordinal);
            for execution_phase in 0..2 {
                let phase_records: Vec<_> = records.iter().filter(|(_, credit)| credit.execution_phase == execution_phase).collect();
                assert_eq!(phase_records.len(), 8);
                assert!(phase_records.iter().any(|(group, _)| *group == 0));
                assert!(phase_records.iter().any(|(group, _)| *group == 1));
                for (_, credit) in phase_records {
                    assert!(credit.profiling);
                    assert_eq!(credit.phase_credit_index, credit.dispatch_ordinal % 8);
                }
            }
        }).await;
    }

    /// Ten seconds of clock time is a deadline, not a delay: every fixture here
    /// registers in microseconds, so reaching it means a genuine failure.
    const REGISTRATION_DEADLINE_NS: i64 = 10_000_000_000;

    /// An incomplete registration must name WHICH worker groups never reported
    /// their credit lane up, not only how many did: with only counts an
    /// operator cannot tell which pod, rank or child to inspect. Groups 0 and 2
    /// register here; group 1 is the missing one.
    #[tokio::test(start_paused = true)]
    async fn incomplete_registration_names_the_missing_worker_group_ids() {
        let (mut issuer, mut source, mut ends) =
            controller(3, CorpusConversationCursor::uniform(4, 1));
        // Keep every lane half alive: a closed lane would take the transport
        // closure arm instead of the deadline arm.
        let mut halves = Vec::new();
        for group in [2_u32, 0] {
            let (commands, mut events) = ends.remove(group as usize).split();
            events
                .send(&WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(group),
                    worker_slots: 1,
                    at: Tick(0),
                })
                .await
                .expect("reports its lane up");
            halves.push((commands, events));
        }
        let error = issuer
            .await_worker_groups(&mut source, 3, 1_000_000_000)
            .await
            .expect_err("group 1 never registers");
        assert!(
            matches!(
                error,
                CreditIssuerError::RegistrationIncomplete {
                    registered: 2,
                    expected: 3,
                    ..
                }
            ),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(
            [
                "[1]",
                "group 1",
                "groups 1",
                "ids 1",
                "id 1",
                "(1)",
                "missing 1"
            ]
            .iter()
            .any(|named| message.contains(named)),
            "the registration failure must name the missing worker group id 1, not just \
             counts: {message}"
        );
        drop(halves);
    }

    #[tokio::test(start_paused = true)]
    async fn the_issuer_spends_its_request_budget_exactly_once() {
        const BUDGET: u64 = 40;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(3, CorpusConversationCursor::uniform(16, 1));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Return(CreditReturnKind::Normal),
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 3, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("every worker group reports its lane up");

                let outcome = issuer
                    .run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: Some(BUDGET),
                            concurrency: Some(4),
                            ..IssuerPhase::default()
                        }],
                    )
                    .await
                    .expect("the phase completes");

                assert_eq!(outcome.issued, BUDGET);
                assert_eq!(outcome.terminals.normal, BUDGET, "{:?}", outcome.terminals);
                assert_eq!(outcome.terminals.total(), BUDGET);
                assert_eq!(issuer.in_flight(), 0, "the phase drained its own tail");
                assert_eq!(
                    outcome.placements.values().sum::<u64>(),
                    BUDGET,
                    "every issued credit was placed on exactly one worker group"
                );
                assert_eq!(
                    outcome.placements.len(),
                    3,
                    "least-loaded placement must use the whole idle topology"
                );
                assert_eq!(log.borrow().len(), BUDGET as usize);
                // Dispatch ordinals are dense over the phase, so merged records
                // keep one authoritative run-wide order.
                let mut ordinals: Vec<u64> = log
                    .borrow()
                    .iter()
                    .map(|(_, dispatch)| dispatch.dispatch_ordinal)
                    .collect();
                ordinals.sort_unstable();
                assert_eq!(ordinals, (0..BUDGET).collect::<Vec<_>>());
            })
            .await;
    }

    /// What each scripted graph loop worker group saw, in lane order: a credit,
    /// or `None` for the loop finish.
    type GraphLoopLog = Rc<RefCell<Vec<(u32, Option<CreditDispatch>)>>>;

    /// A worker group running graph loop lane instances: it reports a lane
    /// past its slice on the lane's first recycled instance, returns every
    /// instance, and logs the loop finish in lane order with the credits.
    async fn scripted_graph_loop_worker_group(
        worker_group_id: u32,
        mut lane: LoopbackWorkerGroupCredits,
        log: GraphLoopLog,
    ) {
        use aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstanceKind;
        let worker = worker_group_worker_id(worker_group_id);
        if lane
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker.clone(),
                worker_slots: 2,
                at: Tick(0),
            })
            .await
            .is_err()
        {
            return;
        }
        loop {
            let Ok(Some(frame)) = WorkerGroupCreditClient::recv(&mut lane).await else {
                return;
            };
            match &frame.command {
                ControllerCreditCommand::Credit(dispatch) => {
                    log.borrow_mut()
                        .push((worker_group_id, Some(dispatch.as_ref().clone())));
                    let instance = dispatch.graph_loop.expect("every loop credit names a lane");
                    if let GraphLoopInstanceKind::Replay { advances: 1.., .. } = instance.kind {
                        let passed = WorkerGroupCreditEvent::GraphLoopSlicePassed {
                            worker: worker.clone(),
                            phase: 0,
                            lane: instance.lane,
                            at: Tick(0),
                        };
                        if lane.send(&passed).await.is_err() {
                            return;
                        }
                    }
                    let returned = WorkerGroupCreditEvent::Return(CreditReturnEvent {
                        worker: worker.clone(),
                        credit: dispatch.credit,
                        kind: CreditReturnKind::Normal,
                        at: Tick(0),
                        context_overflow: false,
                        end_conversation_on_truncation: false,
                        completion_error:
                            aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                    });
                    if lane.send(&returned).await.is_err() {
                        return;
                    }
                }
                ControllerCreditCommand::FinishGraphLoop { phase } => {
                    assert_eq!(*phase, 0);
                    log.borrow_mut().push((worker_group_id, None));
                }
                ControllerCreditCommand::Shutdown { .. } => return,
                _ => {}
            }
        }
    }

    /// The controller drives the graph loop's lanes across worker groups: on
    /// a loop with no lane to prime (so its WARMUP is empty) PROFILING opens
    /// every lane at once with no continued primer, every lane instance
    /// carries its identity to the group, slice reports from either group
    /// retire lanes, and the last one makes the controller finish the loop on
    /// every group after its credits, with the phase ending once every
    /// instance returned. Primed lanes are covered by the phase pair in
    /// `a_loop_warmup_hands_its_lane_frontier_to_profiling`.
    #[tokio::test(start_paused = true)]
    async fn the_issuer_drives_graph_loop_lanes_and_finishes_the_loop_on_every_group() {
        use aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstanceKind;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(1, 1));
                // A graph-loop phase reads the graph control authority, which
                // must be enabled before registration (production enables it
                // for any graph-mode phase).
                issuer = issuer.with_graph_control().unwrap();
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_graph_loop_worker_group(
                        worker_group_id as u32,
                        end,
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");
                let loop_facts = crate::kernel::distributed_hooks::DistributedGraphLoopFacts {
                    primed_lanes: vec![false, false],
                    loop_digest: [3; 32],
                };
                let outcome = issuer
                    .run(
                        &mut source,
                        &[IssuerPhase {
                            concurrency: Some(2),
                            graph_loop: Some(loop_facts),
                            ..IssuerPhase::default()
                        }],
                    )
                    .await
                    .expect("the loop phase ends on its own");
                assert_eq!(issuer.in_flight(), 0, "the finish drained every instance");
                assert_eq!(outcome.terminals.normal, outcome.issued);
                settle().await;

                let log = log.borrow();
                let dispatches: Vec<&CreditDispatch> = log
                    .iter()
                    .filter_map(|(_, dispatch)| dispatch.as_ref())
                    .collect();
                assert_eq!(dispatches.len() as u64, outcome.issued);
                let instance = |dispatch: &CreditDispatch| {
                    let instance = dispatch.graph_loop.expect("a lane instance");
                    assert_eq!(instance.loop_digest, [3; 32]);
                    (instance.lane, instance.kind)
                };
                assert!(
                    dispatches
                        .iter()
                        .all(|d| instance(d).1 != GraphLoopInstanceKind::Primer),
                    "a loop with no primed lane issues no primer: {dispatches:?}"
                );
                let mut firsts: Vec<_> = dispatches[0..2].iter().map(|d| instance(d)).collect();
                firsts.sort_by_key(|(lane, _)| *lane);
                assert_eq!(
                    firsts,
                    vec![
                        (
                            0,
                            GraphLoopInstanceKind::Replay {
                                advances: 0,
                                continues_primer: None
                            }
                        ),
                        (
                            1,
                            GraphLoopInstanceKind::Replay {
                                advances: 0,
                                continues_primer: None
                            }
                        ),
                    ]
                );
                // Each group saw the finish exactly once, after every credit
                // the controller placed on it.
                for group in [0, 1] {
                    let entries: Vec<bool> = log
                        .iter()
                        .filter(|(owner, _)| *owner == group)
                        .map(|(_, dispatch)| dispatch.is_none())
                        .collect();
                    assert_eq!(entries.iter().filter(|finish| **finish).count(), 1);
                    assert_eq!(entries.last(), Some(&true), "group {group}: {entries:?}");
                }
                assert_eq!(
                    outcome.placements.len(),
                    2,
                    "both groups ran lane instances"
                );
            })
            .await;
    }

    /// What each scripted loop-pair worker group saw: the phase of every loop
    /// finish and every credit it was handed.
    type LoopPairLog = Rc<RefCell<Vec<(u32, Option<u32>, Option<CreditDispatch>)>>>;

    /// A worker group running a loop's WARMUP-then-PROFILING pair: it logs
    /// every credit and loop finish with its phase, reports a lane past its
    /// slice on the profiling phase's first recycled instance, and returns
    /// every instance.
    async fn scripted_loop_pair_worker_group(
        worker_group_id: u32,
        mut lane: LoopbackWorkerGroupCredits,
        log: LoopPairLog,
    ) {
        use aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstanceKind;
        let worker = worker_group_worker_id(worker_group_id);
        if lane
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker.clone(),
                worker_slots: 2,
                at: Tick(0),
            })
            .await
            .is_err()
        {
            return;
        }
        loop {
            let Ok(Some(frame)) = WorkerGroupCreditClient::recv(&mut lane).await else {
                return;
            };
            match &frame.command {
                ControllerCreditCommand::Credit(dispatch) => {
                    log.borrow_mut()
                        .push((worker_group_id, None, Some(dispatch.as_ref().clone())));
                    let instance = dispatch.graph_loop.expect("every loop credit names a lane");
                    if let GraphLoopInstanceKind::Replay { advances: 1.., .. } = instance.kind {
                        // The pair is WARMUP at 0 and PROFILING at 1.
                        let passed = WorkerGroupCreditEvent::GraphLoopSlicePassed {
                            worker: worker.clone(),
                            phase: 1,
                            lane: instance.lane,
                            at: Tick(0),
                        };
                        if lane.send(&passed).await.is_err() {
                            return;
                        }
                    }
                    let returned = WorkerGroupCreditEvent::Return(CreditReturnEvent {
                        worker: worker.clone(),
                        credit: dispatch.credit,
                        kind: CreditReturnKind::Normal,
                        at: Tick(0),
                        context_overflow: false,
                        end_conversation_on_truncation: false,
                        completion_error:
                            aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                    });
                    if lane.send(&returned).await.is_err() {
                        return;
                    }
                }
                ControllerCreditCommand::FinishGraphLoop { phase } => {
                    log.borrow_mut().push((worker_group_id, Some(*phase), None));
                }
                ControllerCreditCommand::Shutdown { .. } => return,
                _ => {}
            }
        }
    }

    /// PROFILING never adopts a primer: a profiling phase that opens a primed
    /// lane with no WARMUP ahead of it fails before issuing anything, rather
    /// than priming under PROFILING (which every worker group would refuse).
    #[tokio::test(start_paused = true)]
    async fn a_loop_profiling_phase_refuses_to_open_before_its_warmup_barrier() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let log = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(1, 1));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_graph_loop_worker_group(
                        worker_group_id as u32,
                        end,
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");
                let loop_facts = crate::kernel::distributed_hooks::DistributedGraphLoopFacts {
                    primed_lanes: vec![true, false],
                    loop_digest: [5; 32],
                };
                let error = issuer
                    .run(
                        &mut source,
                        &[IssuerPhase {
                            name: "profiling".to_owned(),
                            profiling: true,
                            concurrency: Some(2),
                            graph_loop: Some(loop_facts),
                            ..IssuerPhase::default()
                        }],
                    )
                    .await
                    .expect_err("PROFILING must not open a lane whose primer never ran");
                assert!(
                    error.to_string().contains("before its WARMUP barrier"),
                    "{error}"
                );
                assert!(
                    log.borrow().iter().all(|(_, dispatch)| dispatch.is_none()),
                    "nothing was issued: {:?}",
                    log.borrow()
                );
            })
            .await;
    }

    /// The loop's WARMUP and PROFILING phases share one lane frontier across
    /// the phase boundary: WARMUP issues exactly the plan's primers, and
    /// PROFILING reopens the same lanes so its first replay continues the
    /// primer's credit index. A boundary that dropped the lanes would re-prime
    /// inside PROFILING and lose every cursor advance.
    #[tokio::test(start_paused = true)]
    async fn a_loop_warmup_hands_its_lane_frontier_to_profiling() {
        use aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstanceKind;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: LoopPairLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(1, 1));
                // A graph-loop phase reads the graph control authority, which
                // must be enabled before registration (production enables it
                // for any graph-mode phase).
                issuer = issuer.with_graph_control().unwrap();
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_loop_pair_worker_group(
                        worker_group_id as u32,
                        end,
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");
                let loop_facts = crate::kernel::distributed_hooks::DistributedGraphLoopFacts {
                    primed_lanes: vec![true, false],
                    loop_digest: [7; 32],
                };
                let outcome = issuer
                    .run(
                        &mut source,
                        &[
                            IssuerPhase {
                                name: "warmup".to_owned(),
                                is_warmup: true,
                                requests: Some(1),
                                concurrency: Some(2),
                                graph_loop: Some(loop_facts.clone()),
                                ..IssuerPhase::default()
                            },
                            IssuerPhase {
                                name: "profiling".to_owned(),
                                profiling: true,
                                concurrency: Some(2),
                                graph_loop: Some(loop_facts),
                                ..IssuerPhase::default()
                            },
                        ],
                    )
                    .await
                    .expect("both loop phases end on their own");
                assert_eq!(issuer.in_flight(), 0, "the finish drained every instance");
                assert_eq!(outcome.terminals.normal, outcome.issued);
                settle().await;

                let log = log.borrow();
                let dispatches: Vec<&CreditDispatch> = log
                    .iter()
                    .filter_map(|(_, _, dispatch)| dispatch.as_ref())
                    .collect();
                let instance = |dispatch: &CreditDispatch| {
                    let instance = dispatch.graph_loop.expect("a lane instance");
                    (instance.lane, instance.kind)
                };
                let primers: Vec<_> = dispatches
                    .iter()
                    .filter(|dispatch| instance(dispatch).1 == GraphLoopInstanceKind::Primer)
                    .collect();
                assert_eq!(
                    primers.len(),
                    1,
                    "PROFILING must not re-prime the lanes the warmup already primed: {log:?}"
                );
                assert_eq!(
                    instance(primers[0]),
                    (0, GraphLoopInstanceKind::Primer),
                    "the warmup issues exactly the plan's one primer, on lane 0"
                );
                assert_eq!(primers[0].phase_credit_index, 0);

                // Every lane's first replay continues its primer, and lane 0's
                // names the credit index WARMUP minted.
                let mut firsts: Vec<_> = dispatches
                    .iter()
                    .filter_map(|dispatch| match instance(dispatch) {
                        (
                            lane,
                            GraphLoopInstanceKind::Replay {
                                advances: 0,
                                continues_primer,
                            },
                        ) => Some((lane, continues_primer)),
                        _ => None,
                    })
                    .collect();
                firsts.sort_by_key(|(lane, _)| *lane);
                assert_eq!(firsts, vec![(0, Some(0)), (1, None)]);

                // Only PROFILING takes the loop finish: the warmup's cursor
                // exhausts on its own, and finishing it early would truncate
                // primers still on the wire.
                for group in [0, 1] {
                    let finishes: Vec<u32> = log
                        .iter()
                        .filter(|(owner, _, _)| *owner == group)
                        .filter_map(|(_, phase, _)| *phase)
                        .collect();
                    assert_eq!(finishes, vec![1], "group {group}: {log:?}");
                }
            })
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn full_pass_warmup_placement_is_phase_local_and_uneven() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(4, 1));
                let mut issuer =
                    issuer.with_corpus(ControllerCorpus::in_order(CorpusTurnCounts::uniform(4, 1)));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Return(CreditReturnKind::Normal),
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");
                issuer
                    .run(
                        &mut source,
                        &[
                            IssuerPhase {
                                full_pass: None,
                                sessions: Some(3),
                                concurrency: Some(2),
                                ..IssuerPhase::default()
                            },
                            IssuerPhase {
                                full_pass: Some("profiling".into()),
                                sessions: Some(4),
                                concurrency: Some(2),
                                ..IssuerPhase::default()
                            },
                        ],
                    )
                    .await
                    .expect("warmup and full pass complete");
                let log = log.borrow();
                assert_eq!(log.len(), 7);
                let mut warmup_placements = std::collections::BTreeMap::new();
                for (worker, _) in &log[..3] {
                    *warmup_placements.entry(*worker).or_insert(0_u64) += 1;
                }
                let mut counts = warmup_placements.values().copied().collect::<Vec<_>>();
                counts.sort_unstable();
                assert_eq!(counts, [1, 2], "three warmup credits split two/one");
                let mut full_pass = log[3..].iter().collect::<Vec<_>>();
                full_pass.sort_by_key(|(_, credit)| credit.dispatch_ordinal);
                assert_eq!(
                    full_pass
                        .into_iter()
                        .map(|(_, credit)| credit.conversation_index)
                        .collect::<Vec<_>>(),
                    [3, 0, 1, 2],
                    "the full pass rotates the warmed prefix to the end"
                );
            })
            .await;
    }

    /// The cap is the controller's, not the transport's: worker groups here
    /// never answer, so the only thing that can stop issuance at exactly `CAP`
    /// is the issuer's own in-flight ledger.
    #[tokio::test(start_paused = true)]
    async fn the_concurrency_cap_bounds_credits_in_flight_across_every_worker_group() {
        const CAP: usize = 5;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(64, 1));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Hold,
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let parked = crate::distributed::testing::paused_timeout(
                    Duration::from_millis(400),
                    issuer.run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: Some(1_000),
                            concurrency: Some(CAP),
                            ..IssuerPhase::default()
                        }],
                    ),
                )
                .await;
                assert!(
                    parked.is_err(),
                    "a phase whose credits never return must park, not complete"
                );
                assert_eq!(
                    log.borrow().len(),
                    CAP,
                    "the issuer dispatched past its own concurrency cap"
                );
                assert_eq!(issuer.in_flight(), CAP);
            })
            .await;
    }

    /// A `sessions` bound stops the issuer *starting* sessions, and every
    /// session it did start still runs to its own authored turn count — the
    /// same split `aiperf_workloads::timing::stop::SessionCount` makes between
    /// `can_start_new_session` and `can_send_any`. A phase that instead stopped
    /// at N *requests* would truncate multi-turn conversations mid-session.
    #[tokio::test(start_paused = true)]
    async fn a_session_bounded_phase_runs_exactly_its_sessions_to_completion() {
        const SESSIONS: u64 = 4;
        const TURNS: u32 = 3;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(64, TURNS));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Return(CreditReturnKind::Normal),
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let outcome = issuer
                    .run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: None,
                            sessions: Some(SESSIONS),
                            concurrency: Some(2),
                            ..IssuerPhase::default()
                        }],
                    )
                    .await
                    .expect("the phase completes");

                let expected = SESSIONS * u64::from(TURNS);
                assert_eq!(
                    outcome.issued, expected,
                    "a session-bounded phase issues every turn of exactly {SESSIONS} sessions"
                );
                let sessions: std::collections::BTreeSet<_> = log
                    .borrow()
                    .iter()
                    .map(|(_, dispatch)| dispatch.x_correlation_id.clone())
                    .collect();
                assert_eq!(sessions.len(), SESSIONS as usize);
                assert_eq!(issuer.in_flight(), 0);
            })
            .await;
    }

    /// A worker's truncation signal retires the conversation on the controller,
    /// releases the session-turn reservation, and accounts every skipped turn.
    /// Two groups prove this is fleet-level admission rather than a local hook.
    /// The warmup retirement releases admission but stays out of the counters.
    #[tokio::test(start_paused = true)]
    async fn truncation_retires_session_bounded_conversations_across_worker_groups() {
        const TOTAL_SESSIONS: u64 = 3;
        const PROFILING_SESSIONS: u64 = 2;
        const TURNS: u32 = 4;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(64, TURNS));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Truncated,
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let outcome = issuer
                    .run(
                        &mut source,
                        &[
                            IssuerPhase {
                                sessions: Some(TOTAL_SESSIONS - PROFILING_SESSIONS),
                                concurrency: Some(2),
                                ..IssuerPhase::default()
                            },
                            IssuerPhase {
                                profiling: true,
                                sessions: Some(PROFILING_SESSIONS),
                                concurrency: Some(2),
                                ..IssuerPhase::default()
                            },
                        ],
                    )
                    .await
                    .expect("truncation releases every session reservation");

                assert_eq!(outcome.issued, TOTAL_SESSIONS);
                assert_eq!(outcome.terminals.normal, TOTAL_SESSIONS);
                assert_eq!(outcome.sessions_ended_on_truncation, PROFILING_SESSIONS);
                assert_eq!(
                    outcome.turns_skipped_on_truncation,
                    PROFILING_SESSIONS * u64::from(TURNS - 1)
                );
                assert_eq!(outcome.placements.len(), 2);
                assert!(
                    log.borrow()
                        .iter()
                        .all(|(_, credit)| credit.turn_index == 0)
                );
                assert_eq!(issuer.in_flight(), 0);
                assert_eq!(issuer.sessions_with_unsent_turns, 0);
            })
            .await;
    }

    #[test]
    fn truncation_attribution_is_capped_by_budget_reservations_and_sending_state() {
        let settle = |cap, reserved, sending_open, deadline| {
            let (mut issuer, _source, _ends) =
                controller(1, CorpusConversationCursor::uniform(1, 4));
            let planned = issuer.cursor.next_new_session().unwrap().unwrap();
            issuer.in_flight.insert(CreditId(0), planned);
            issuer.sessions_with_unsent_turns = 1;
            issuer.current_phase_profiling = true;
            issuer.phase_issued = 1;
            issuer.phase_request_cap = cap;
            issuer.truncation_reserved_requests = reserved;
            issuer.phase_sending_open = sending_open;
            issuer.phase_deadline_ns = deadline;
            issuer
                .settle_with_detail(
                    CreditId(0),
                    CreditReturnKind::Normal,
                    aiperf_workloads::routing::events::ReturnDetail {
                        end_conversation_on_truncation: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(issuer.sessions_with_unsent_turns, 0);
            issuer.outcome.clone()
        };

        let exhausted = settle(Some(1), 0, true, None);
        assert_eq!(exhausted.sessions_ended_on_truncation, 0);
        assert_eq!(exhausted.turns_skipped_on_truncation, 0);

        let partial = settle(Some(2), 0, true, None);
        assert_eq!(partial.sessions_ended_on_truncation, 1);
        assert_eq!(partial.turns_skipped_on_truncation, 1);

        let already_reserved = settle(Some(4), 2, true, None);
        assert_eq!(already_reserved.sessions_ended_on_truncation, 1);
        assert_eq!(already_reserved.turns_skipped_on_truncation, 1);

        let closed = settle(None, 0, false, None);
        assert_eq!(closed.sessions_ended_on_truncation, 0);
        assert_eq!(closed.turns_skipped_on_truncation, 0);

        let past_deadline = settle(None, 0, true, Some(0));
        assert_eq!(past_deadline.sessions_ended_on_truncation, 0);
        assert_eq!(past_deadline.turns_skipped_on_truncation, 0);
    }

    /// Truncation returns preserve successful terminals but retire unsent turns
    /// and sticky placement state, allowing session bounds to complete without
    /// skewing subsequent least-loaded placement.
    #[tokio::test(start_paused = true)]
    async fn truncated_conversations_complete_without_continuations_or_sticky_leaks() {
        const SESSIONS: u64 = 2;
        const GROUPS: u32 = 2;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(GROUPS, CorpusConversationCursor::uniform(4, 3));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::ReturnOnTruncation,
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, GROUPS, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let outcome = crate::distributed::testing::paused_timeout(
                    Duration::from_secs(1),
                    issuer.run(
                        &mut source,
                        &[IssuerPhase {
                            sessions: Some(SESSIONS),
                            concurrency: Some(GROUPS as usize),
                            ..IssuerPhase::default()
                        }],
                    ),
                )
                .await
                .expect("truncated final sessions must not strand the phase")
                .expect("the phase completes");

                assert_eq!(outcome.issued, SESSIONS);
                assert_eq!(outcome.terminals.normal, SESSIONS);
                assert_eq!(
                    log.borrow().len(),
                    SESSIONS as usize,
                    "no continuation was dispatched"
                );
                let sessions: std::collections::BTreeSet<_> = log
                    .borrow()
                    .iter()
                    .map(|(_, dispatch)| dispatch.x_correlation_id.clone())
                    .collect();
                assert_eq!(sessions.len(), SESSIONS as usize);
                for session in &sessions {
                    assert_eq!(
                        issuer.dispatcher.router().placement_of(session),
                        None,
                        "truncated session retained its sticky root"
                    );
                }
                for worker_group_id in 0..GROUPS {
                    assert_eq!(
                        issuer
                            .dispatcher
                            .router()
                            .active_sessions(worker_group_id)
                            .unwrap(),
                        0,
                        "truncated sessions retained an active-session charge"
                    );
                }
                assert_eq!(issuer.in_flight(), 0);
                assert_eq!(issuer.sessions_with_unsent_turns, 0);
            })
            .await;
    }

    /// The prefill gate is real admission, not bookkeeping: with a group that
    /// never reports a first token, issuance stops at the prefill cap even
    /// though no concurrency cap is authored.
    #[tokio::test(start_paused = true)]
    async fn the_prefill_gate_bounds_credits_awaiting_a_first_token() {
        const PREFILL: usize = 3;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(64, 1));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Hold,
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let parked = crate::distributed::testing::paused_timeout(
                    Duration::from_millis(400),
                    issuer.run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: Some(1_000),
                            concurrency: None,
                            prefill_concurrency: Some(PREFILL),
                            ..IssuerPhase::default()
                        }],
                    ),
                )
                .await;
                assert!(
                    parked.is_err(),
                    "a prefill-gated phase must park at its cap"
                );
                assert_eq!(log.borrow().len(), PREFILL);
                assert_eq!(issuer.awaiting_first_token(), PREFILL);
            })
            .await;
    }

    /// The prefill gate is phase-shape-agnostic — a `user_centric`
    /// phase's population cursor yields credits that park at the same cap, with
    /// the same first-token release, as any rate phase's. Admission-level
    /// carriage of the cap is pinned in
    /// `credit_activation::tests::a_user_centric_phase_is_admitted_with_its_prefill_pool`.
    #[tokio::test(start_paused = true)]
    async fn a_user_centric_population_parks_on_the_prefill_gate() {
        const PREFILL: usize = 2;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(64, 3));
                let mut issuer = issuer
                    .with_corpus(ControllerCorpus::in_order(CorpusTurnCounts::uniform(64, 3)));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Hold,
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let parked = crate::distributed::testing::paused_timeout(
                    Duration::from_millis(400),
                    issuer.run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: Some(1_000),
                            prefill_concurrency: Some(PREFILL),
                            user_centric: Some(UserCentricShape {
                                users: 8,
                                request_rate: 1_000.0,
                                average_turns: 3,
                            }),
                            ..IssuerPhase::default()
                        }],
                    ),
                )
                .await;
                assert!(
                    parked.is_err(),
                    "a prefill-gated user-centric phase must park at its cap"
                );
                assert_eq!(log.borrow().len(), PREFILL);
                assert_eq!(issuer.awaiting_first_token(), PREFILL);
            })
            .await;
    }

    /// The release signal is the first token, not the terminal. A group that
    /// reports `FirstToken` and then holds the credit keeps it in flight —
    /// `concurrency` still counts it — while the prefill slot is already free,
    /// so issuance runs on to the concurrency cap.
    #[tokio::test(start_paused = true)]
    async fn a_first_token_releases_its_prefill_slot_while_the_credit_is_still_in_flight() {
        const PREFILL: usize = 2;
        const CONCURRENCY: usize = 7;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(64, 1));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::FirstTokenThenHold,
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let parked = crate::distributed::testing::paused_timeout(
                    Duration::from_millis(400),
                    issuer.run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: Some(1_000),
                            concurrency: Some(CONCURRENCY),
                            prefill_concurrency: Some(PREFILL),
                            ..IssuerPhase::default()
                        }],
                    ),
                )
                .await;
                assert!(
                    parked.is_err(),
                    "nothing ever terminates, so the phase parks"
                );
                assert_eq!(
                    log.borrow().len(),
                    CONCURRENCY,
                    "first tokens must free prefill slots, leaving concurrency as the bound"
                );
                assert_eq!(
                    issuer.awaiting_first_token(),
                    0,
                    "every credit reported a first token"
                );
                assert_eq!(issuer.in_flight(), CONCURRENCY);
            })
            .await;
    }

    /// A `FirstToken` naming a credit this issuer placed on a DIFFERENT
    /// worker group must not release that credit's prefill slot: credit ids
    /// are a dense counter from 0, so an unchecked release would let any
    /// registered group drain the set by spamming ids it never received,
    /// uncapping `prefill_concurrency` fleet-wide. Only the owning group's
    /// report releases it.
    #[tokio::test(start_paused = true)]
    async fn a_first_token_from_a_non_owning_worker_group_does_not_release_its_slot() {
        const PREFILL: usize = 1;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(64, 1));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Hold,
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let _ = crate::distributed::testing::paused_timeout(
                    Duration::from_millis(200),
                    issuer.run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: Some(1_000),
                            concurrency: None,
                            prefill_concurrency: Some(PREFILL),
                            ..IssuerPhase::default()
                        }],
                    ),
                )
                .await;
                assert_eq!(
                    issuer.awaiting_first_token(),
                    PREFILL,
                    "the phase parked at its cap"
                );

                let (owning_group, dispatch) = log
                    .borrow()
                    .first()
                    .cloned()
                    .expect("one credit was dispatched");
                let forger = if owning_group == 0 { 1 } else { 0 };

                let forged = WorkerGroupCreditFrame::new(
                    forger,
                    0,
                    WorkerGroupCreditEvent::FirstToken(
                        aiperf_workloads::routing::events::CreditHeartbeatEvent {
                            worker: worker_group_worker_id(forger),
                            credit: dispatch.credit,
                            at: Tick(0),
                        },
                    ),
                );
                issuer.apply_event(&forged).expect("frame is well-formed");
                assert_eq!(
                    issuer.awaiting_first_token(),
                    PREFILL,
                    "a FirstToken from a group that never received this credit must not \
                     release its prefill slot"
                );

                let genuine = WorkerGroupCreditFrame::new(
                    owning_group,
                    1,
                    WorkerGroupCreditEvent::FirstToken(
                        aiperf_workloads::routing::events::CreditHeartbeatEvent {
                            worker: worker_group_worker_id(owning_group),
                            credit: dispatch.credit,
                            at: Tick(0),
                        },
                    ),
                );
                issuer.apply_event(&genuine).expect("frame is well-formed");
                assert_eq!(
                    issuer.awaiting_first_token(),
                    0,
                    "the owning group's own report releases the slot"
                );
            })
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn a_multiturn_session_keeps_every_turn_on_one_worker_group() {
        const CONVERSATIONS: u64 = 5;
        const TURNS: u32 = 3;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(4, CorpusConversationCursor::uniform(CONVERSATIONS, TURNS));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Return(CreditReturnKind::Normal),
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 4, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let budget = CONVERSATIONS * u64::from(TURNS);
                let outcome = issuer
                    .run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: Some(budget),
                            concurrency: Some(2),
                            ..IssuerPhase::default()
                        }],
                    )
                    .await
                    .expect("the phase completes");
                assert_eq!(outcome.issued, budget);
                assert_eq!(outcome.terminals.normal, budget);

                let mut by_session: BTreeMap<String, Vec<(u32, u32, bool)>> = BTreeMap::new();
                for (worker_group_id, dispatch) in log.borrow().iter() {
                    by_session
                        .entry(dispatch.x_correlation_id.to_string())
                        .or_default()
                        .push((
                            *worker_group_id,
                            dispatch.turn_index,
                            dispatch.is_final_turn,
                        ));
                }
                // The budget bounds *turns*, not conversations, so the tail of
                // the phase can leave a session part-way through. What must
                // hold for every session is the routing contract.
                assert!(
                    by_session.len() >= CONVERSATIONS as usize,
                    "a {budget}-turn budget over {TURNS}-turn conversations must open at \
                     least {CONVERSATIONS} sessions, opened {}",
                    by_session.len()
                );
                assert_eq!(
                    by_session.values().map(Vec::len).sum::<usize>(),
                    budget as usize
                );
                let mut complete = 0usize;
                for (session, turns) in &by_session {
                    assert_eq!(
                        turns.iter().map(|(_, turn, _)| *turn).collect::<Vec<_>>(),
                        (0..turns.len() as u32).collect::<Vec<_>>(),
                        "{session} did not execute its turns exactly once, in order"
                    );
                    let placed = turns[0].0;
                    assert!(
                        turns.iter().all(|(group, _, _)| *group == placed),
                        "{session} migrated worker groups mid-conversation: {turns:?}"
                    );
                    for (_, turn, is_final) in turns {
                        assert_eq!(
                            *is_final,
                            *turn + 1 == TURNS,
                            "{session} turn {turn} carries the wrong final-turn flag, so \
                             the router's sticky eviction fires on the wrong turn"
                        );
                    }
                    if turns.len() == TURNS as usize {
                        complete += 1;
                    }
                }
                assert!(
                    complete >= CONVERSATIONS as usize - 1,
                    "at most the budget's tail session may be left incomplete, {complete} \
                     of {} ran to their final turn",
                    by_session.len()
                );
            })
            .await;
    }

    async fn assert_issuer_backs_off_draining_sticky_continuation(authored_turns: u32) {
        let continuation_is_final = authored_turns == 2;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, mut ends) = controller_on(
                    2,
                    CorpusConversationCursor::uniform(1, authored_turns),
                    clock.clone(),
                );
                let resume = Rc::new(tokio::sync::Notify::new());
                tokio::task::spawn_local(scripted_worker_group_with_resume(
                    0,
                    ends.remove(0),
                    Answer::Return(CreditReturnKind::Normal),
                    log.clone(),
                    Some(resume.clone()),
                ));
                tokio::task::spawn_local(scripted_worker_group(
                    1,
                    ends.remove(0),
                    Answer::Return(CreditReturnKind::Normal),
                    log.clone(),
                ));
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                // One phase carries the whole conversation: a continuation
                // never crosses a phase boundary. Group 0 starts draining while
                // turn zero is in flight, so the continuation turn zero
                // releases finds its sticky owner unable to accept work.
                let finished: RunCompletion = Rc::new(RefCell::new(None));
                let finished_writer = finished.clone();
                tokio::task::spawn_local(async move {
                    let result = issuer
                        .run(
                            &mut source,
                            &[IssuerPhase {
                                requests: Some(2),
                                concurrency: Some(1),
                                ..IssuerPhase::default()
                            }],
                        )
                        .await;
                    *finished_writer.borrow_mut() = Some((result, issuer));
                });

                for step in 1..=8 {
                    clock.advance_to(step * 1_000_000);
                    settle().await;
                }
                let first = log
                    .borrow()
                    .first()
                    .cloned()
                    .expect("turn zero reached a worker");
                assert_eq!(first.0, 0);
                assert_eq!(first.1.turn_index, 0);
                let session = first.1.x_correlation_id.clone();
                assert!(
                    finished.borrow().is_none(),
                    "the continuation must remain queued while its sticky owner drains"
                );
                assert_eq!(
                    log.borrow().len(),
                    1,
                    "no Credit may reach either worker group during the drain"
                );

                resume.notify_one();
                let mut completed = false;
                for step in 9..=32 {
                    clock.advance_to(step * 1_000_000);
                    settle().await;
                    if finished.borrow().is_some() {
                        completed = true;
                        break;
                    }
                }
                assert!(
                    completed,
                    "restoring the sticky owner must release exactly one queued continuation"
                );
                let (result, issuer) = finished.borrow_mut().take().expect("the completed run");
                let outcome = result.expect("the continuation completes after restoration");
                assert_eq!(outcome.issued, 2);
                assert_eq!(outcome.terminals.normal, 2);

                let log = log.borrow();
                assert_eq!(
                    log.len(),
                    2,
                    "restoration adds exactly one Credit, with no duplicate retry"
                );
                let (owner, continuation) = &log[1];
                assert_eq!(*owner, 0);
                assert_eq!(continuation.turn_index, 1);
                assert_eq!(continuation.is_final_turn, continuation_is_final);
                assert!(
                    log.iter().all(|(group, _)| *group == 0),
                    "both turns must stay on the worker holding the session state"
                );
                drop(log);
                assert_eq!(
                    issuer.dispatcher().router().placement_of(&session),
                    if continuation_is_final { None } else { Some(0) },
                    "final dispatch clears the binding; non-final dispatch preserves it"
                );
            })
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn issuer_nonfinal_continuation_waits_for_draining_sticky_owner() {
        assert_issuer_backs_off_draining_sticky_continuation(3).await;
    }

    #[tokio::test(start_paused = true)]
    async fn issuer_final_continuation_waits_for_draining_sticky_owner() {
        assert_issuer_backs_off_draining_sticky_continuation(2).await;
    }

    /// The same nonvirtual issuance path follows the exact paused arrival grid,
    /// without a host-speed floor or scheduler-jitter tolerance.
    #[tokio::test(start_paused = true)]
    async fn the_arrival_grid_paces_issuance_at_the_configured_rate() {
        const RATE_PER_SEC: f64 = 200.0;
        const BUDGET: u64 = 8;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(1, CorpusConversationCursor::uniform(32, 1));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Return(CreditReturnKind::Normal),
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let clock = issuer.clock.clone();
                let started = clock.now_ns();
                let outcome = issuer
                    .run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: Some(BUDGET),
                            rate_per_sec: Some(RATE_PER_SEC),
                            ..IssuerPhase::default()
                        }],
                    )
                    .await
                    .expect("the phase completes");
                let elapsed = Duration::from_nanos((clock.now_ns() - started) as u64);

                assert_eq!(outcome.issued, BUDGET);
                // The first arrival follows one interval, so the final
                // request cannot fire before BUDGET intervals have elapsed.
                let floor = Duration::from_nanos((BUDGET as f64 * (1e9 / RATE_PER_SEC)) as u64);
                assert!(
                    elapsed == floor,
                    "{BUDGET} credits at {RATE_PER_SEC}/s finished in {elapsed:?}, not \
                     the exact {floor:?} paused arrival-grid duration"
                );
            })
            .await;
    }

    /// A clock that reports SimClock time plus a one-shot stall: once the
    /// inner clock reaches `stall_at_ns`, every read jumps by `stall_ns`.
    /// Sleeps stay relative to the inner clock, so a pace window spanning the
    /// flip oversleeps by exactly the stall — the deterministic stand-in for
    /// real-clock processing stalls of the observed shape class
    /// (shape compatibility, not a reproduction of the live observation).
    struct StallClock {
        inner: Rc<aiperf_core::clock::SimClock>,
        stall_at_ns: i64,
        stall_ns: i64,
    }

    impl Clock for StallClock {
        fn now_ns(&self) -> i64 {
            let inner = self.inner.now_ns();
            inner
                + if inner >= self.stall_at_ns {
                    self.stall_ns
                } else {
                    0
                }
        }

        fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            self.inner.clone().sleep(duration_ns)
        }

        fn is_virtual(&self) -> bool {
            true
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    /// Virtual dispatch instants for one rate phase under a stall clock.
    fn dispatch_offsets_past_a_stall(stall_at_ns: i64, stall_ns: i64) -> Vec<i64> {
        const BUDGET: u64 = 4;
        const RATE_PER_SEC: f64 = 100.0;
        let inner = Rc::new(aiperf_core::clock::SimClock::new());
        let skewed: Rc<dyn Clock> = Rc::new(StallClock {
            inner: inner.clone(),
            stall_at_ns,
            stall_ns,
        });
        let times: Rc<RefCell<Vec<i64>>> = Rc::new(RefCell::new(Vec::new()));
        let (mut issuer, mut source, ends) =
            controller_on(1, CorpusConversationCursor::uniform(64, 1), skewed.clone());
        let recorded = times.clone();
        aiperf_core::clock::drive_sim_body(inner, async move {
            for (worker_group_id, end) in ends.into_iter().enumerate() {
                tokio::task::spawn_local(timed_worker_group(
                    worker_group_id as u32,
                    end,
                    skewed.clone(),
                    recorded.clone(),
                ));
            }
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .expect("registers");
            issuer
                .run(
                    &mut source,
                    &[IssuerPhase {
                        full_pass: None,
                        requests: Some(BUDGET),
                        rate_per_sec: Some(RATE_PER_SEC),
                        ..IssuerPhase::default()
                    }],
                )
                .await
                .expect("the phase completes");
        });
        times.borrow().clone()
    }

    /// Witness: the default-centralized issuer honors the oracle's
    /// bounded re-anchor (pinned aiperf @ 62510dc2b): a stall
    /// beyond `AIPERF_TIMING_MAX_CATCHUP_SECONDS` (10ms default) that strands
    /// the pending tick past the window fires exactly one immediately-due
    /// re-anchored tick and then resumes the interval cadence — no burst.
    #[test]
    fn a_stall_beyond_the_catchup_window_fires_one_reanchored_tick_without_a_burst() {
        // 100/s → 10ms interval. The stall (+22.5ms) lands while pacing toward
        // the second tick: that tick fires 32.5ms after the first (its 10ms
        // pace plus the 22.5ms stall); the following tick's target is then
        // 12.5ms stale — past the window — so it re-anchors and fires at once.
        if crate::distributed::test_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(
                    a_stall_beyond_the_catchup_window_fires_one_reanchored_tick_without_a_burst
                )
            ),
            &[("AIPERF_TIMING_MAX_CATCHUP_SECONDS", Some("0.010"))],
        ) {
            return; // parent: the isolated child carried the assertions
        }
        let offsets = dispatch_offsets_past_a_stall(15_000_000, 22_500_000);
        assert_eq!(
            offsets,
            vec![10_000_000, 42_500_000, 42_500_000, 52_500_000],
            "stall gap, one immediate re-anchored tick, then the cadence resumes"
        );
    }

    /// Control: a stall INSIDE the catch-up window keeps the absolute
    /// schedule — the owed tick fires late but on its original target chain,
    /// with no re-anchor and no immediate extra tick.
    #[test]
    fn a_stall_within_the_catchup_window_keeps_the_absolute_targets() {
        if crate::distributed::test_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(a_stall_within_the_catchup_window_keeps_the_absolute_targets)
            ),
            &[("AIPERF_TIMING_MAX_CATCHUP_SECONDS", Some("0.010"))],
        ) {
            return;
        }
        let offsets = dispatch_offsets_past_a_stall(15_000_000, 5_000_000);
        assert_eq!(
            offsets,
            vec![10_000_000, 25_000_000, 30_000_000, 40_000_000],
            "a sub-window oversleep is absorbed once; the authored targets stand"
        );
    }

    /// The threshold boundary: a 15ms stall puts the third
    /// target exactly 5ms overdue — still inside the 10ms catch-up window —
    /// so the bounded re-anchor fires it immediately and keeps the last
    /// absolute target at 40ms. An issuer that re-anchored EVERY overdue
    /// target would instead re-anchor tick three to 35ms and land the last
    /// tick at 45ms.
    #[test]
    fn a_stall_at_the_catchup_window_boundary_keeps_the_following_absolute_target() {
        if crate::distributed::test_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(
                    a_stall_at_the_catchup_window_boundary_keeps_the_following_absolute_target
                )
            ),
            &[("AIPERF_TIMING_MAX_CATCHUP_SECONDS", Some("0.010"))],
        ) {
            return;
        }
        let offsets = dispatch_offsets_past_a_stall(15_000_000, 15_000_000);
        assert_eq!(
            offsets,
            vec![10_000_000, 35_000_000, 35_000_000, 40_000_000],
            "an at-window overdue target fires once without re-anchoring the schedule"
        );
    }

    /// The window EDGE: a 20ms stall leaves the third target
    /// exactly 10ms overdue — equality stays on the absolute schedule — while
    /// 1ns beyond re-anchors. Together they pin both sides of the threshold
    /// (an unconditional re-anchorer would land the last tick at 50ms/+1ns).
    #[test]
    fn a_stall_exactly_at_the_catchup_window_keeps_the_absolute_targets() {
        if crate::distributed::test_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(a_stall_exactly_at_the_catchup_window_keeps_the_absolute_targets)
            ),
            &[("AIPERF_TIMING_MAX_CATCHUP_SECONDS", Some("0.010"))],
        ) {
            return;
        }
        let offsets = dispatch_offsets_past_a_stall(15_000_000, 20_000_000);
        assert_eq!(
            offsets,
            vec![10_000_000, 40_000_000, 40_000_000, 40_000_000],
            "edge-overdue by exactly the window: fire once, targets stand"
        );
    }

    #[test]
    fn a_stall_one_ns_beyond_the_catchup_window_reanchors_once() {
        if crate::distributed::test_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(a_stall_one_ns_beyond_the_catchup_window_reanchors_once)
            ),
            &[("AIPERF_TIMING_MAX_CATCHUP_SECONDS", Some("0.010"))],
        ) {
            return;
        }
        let offsets = dispatch_offsets_past_a_stall(15_000_000, 20_000_001);
        assert_eq!(
            offsets,
            vec![10_000_000, 40_000_001, 40_000_001, 50_000_001],
            "strictly beyond the window: one re-anchored tick, the schedule shifts"
        );
    }

    /// A worker group that records the virtual instant at which each credit
    /// reached it, and returns it immediately.
    ///
    /// Separate from [`scripted_worker_group`] rather than a parameter on it:
    /// only the pacing tests need a clock reading, and every other test's
    /// assertions are over the dispatch payload alone. Under `SimClock` the
    /// loopback lane costs no virtual time, so the instant recorded here is the
    /// instant the issuer dispatched.
    async fn timed_worker_group(
        worker_group_id: u32,
        lane: LoopbackWorkerGroupCredits,
        clock: Rc<dyn Clock>,
        times: Rc<RefCell<Vec<i64>>>,
    ) {
        timed_worker_group_answering(
            worker_group_id,
            lane,
            clock,
            times,
            Answer::Return(CreditReturnKind::Normal),
        )
        .await;
    }

    /// The same, with the answer under test's control.
    ///
    /// [`Answer::Hold`] is what makes an admission *cap* observable: with
    /// immediate returns nothing is ever in flight, so no cap can bind and a
    /// ramp over one has nothing to show.
    async fn timed_worker_group_answering(
        worker_group_id: u32,
        mut lane: LoopbackWorkerGroupCredits,
        clock: Rc<dyn Clock>,
        times: Rc<RefCell<Vec<i64>>>,
        answer: Answer,
    ) {
        if lane
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(worker_group_id),
                worker_slots: 2,
                at: Tick(0),
            })
            .await
            .is_err()
        {
            return;
        }
        let mut sequence = 1_u64;
        while let Ok(Some(frame)) = WorkerGroupCreditClient::recv(&mut lane).await {
            match &frame.command {
                ControllerCreditCommand::Credit(dispatch) => {
                    times.borrow_mut().push(clock.now_ns());
                    let event = match answer {
                        Answer::Hold => continue,
                        Answer::Return(kind) => WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                worker: worker_group_worker_id(worker_group_id),
                                credit: dispatch.credit,
                                kind,
                                at: Tick(0),
                                context_overflow: false,
                                end_conversation_on_truncation: false,
                                completion_error:
                                    aiperf_workloads::routing::events::CompletionEvidence::Unknown,
                            }),
                        ),
                        Answer::RefuseBeforeIssue => WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                worker: worker_group_worker_id(worker_group_id),
                                credit: dispatch.credit,
                                kind: CreditReturnKind::Failed,
                                at: Tick(0),
                                context_overflow: false,
                                end_conversation_on_truncation: false,
                                completion_error:
                                    aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                            }),
                        ),
                        Answer::ReturnOnTruncation => WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                worker: worker_group_worker_id(worker_group_id),
                                credit: dispatch.credit,
                                kind: CreditReturnKind::Normal,
                                at: Tick(0),
                                context_overflow: false,
                                end_conversation_on_truncation: true,
                                completion_error:
                                    aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                            }),
                        ),
                        Answer::Truncated => WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                worker: worker_group_worker_id(worker_group_id),
                                credit: dispatch.credit,
                                kind: CreditReturnKind::Normal,
                                at: Tick(0),
                                context_overflow: false,
                                end_conversation_on_truncation: true,
                                completion_error:
                                    aiperf_workloads::routing::events::CompletionEvidence::Absent,
                            }),
                        ),
                        Answer::FirstTokenThenHold => WorkerGroupCreditFrame::new(
                            worker_group_id,
                            sequence,
                            WorkerGroupCreditEvent::FirstToken(
                                aiperf_workloads::routing::events::CreditHeartbeatEvent {
                                    worker: worker_group_worker_id(worker_group_id),
                                    credit: dispatch.credit,
                                    at: Tick(0),
                                },
                            ),
                        ),
                    };
                    sequence += 1;
                    if lane.send(&event.event).await.is_err() {
                        return;
                    }
                }
                ControllerCreditCommand::Shutdown { .. } => return,
                _ => {}
            }
        }
    }

    fn delayed_rate_dispatches(
        turns: u32,
        response_ns: i64,
        duration_ns: Option<i64>,
        sessions: Option<u64>,
        pattern: ArrivalPattern,
    ) -> Vec<(i64, u32, u64)> {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        let observed = Rc::new(RefCell::new(Vec::new()));
        let recorded = observed.clone();
        let (mut issuer, mut source, mut ends) = controller_on(
            1,
            CorpusConversationCursor::uniform(16, turns),
            injected.clone(),
        );
        aiperf_core::clock::drive_sim_body(clock, async move {
            let mut lane = ends.pop().unwrap();
            let worker_clock = injected.clone();
            tokio::task::spawn_local(async move {
                lane.send(&WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(0),
                    worker_slots: 1,
                    at: Tick(0),
                })
                .await
                .unwrap();
                while let Some(frame) = WorkerGroupCreditClient::recv(&mut lane).await.unwrap() {
                    if let ControllerCreditCommand::Credit(dispatch) = frame.command {
                        recorded.borrow_mut().push((
                            worker_clock.now_ns(),
                            dispatch.turn_index,
                            dispatch.dispatch_ordinal,
                        ));
                        worker_clock.clone().sleep(response_ns).await;
                        lane.send(&WorkerGroupCreditEvent::Return(CreditReturnEvent {
                            worker: worker_group_worker_id(0),
                            credit: dispatch.credit,
                            kind: CreditReturnKind::Normal,
                            at: Tick(worker_clock.now_ns().try_into().unwrap()),
                            context_overflow: false,
                            end_conversation_on_truncation: false,
                            completion_error:
                                aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                        }))
                        .await
                        .unwrap();
                    }
                }
            });
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .unwrap();
            issuer
                .run(
                    &mut source,
                    &[IssuerPhase {
                        full_pass: None,
                        requests: Some(3),
                        concurrency: Some(1),
                        rate_per_sec: Some(10.0),
                        duration_ns,
                        sessions,
                        arrival: ArrivalShape {
                            pattern,
                            ..ArrivalShape::default()
                        },
                        ..IssuerPhase::default()
                    }],
                )
                .await
                .unwrap();
        });
        observed.borrow().clone()
    }

    #[test]
    fn rate_slots_skip_full_caps_without_spending_request_ordinals() {
        assert_eq!(
            delayed_rate_dispatches(1, 150_000_000, None, None, ArrivalPattern::Constant),
            vec![
                (100_000_000, 0, 0),
                (300_000_000, 0, 1),
                (500_000_000, 0, 2),
            ]
        );
        assert_eq!(
            delayed_rate_dispatches(
                1,
                150_000_000,
                Some(500_000_000),
                None,
                ArrivalPattern::Constant
            ),
            vec![(100_000_000, 0, 0), (300_000_000, 0, 1),]
        );
    }

    #[test]
    fn poisson_cap_skips_consume_intervals_not_successful_credit_positions() {
        let mut intervals = make_interval_generator(
            ArrivalPattern::Poisson,
            Some(10.0),
            None,
            ArrivalShape::default().rng_root,
        )
        .unwrap();
        let mut target = intervals.next_interval_ns();
        let mut busy_until = 0;
        let mut expected = Vec::new();
        let mut attempts = 0;
        while expected.len() < 3 {
            let following = intervals.next_interval_ns();
            attempts += 1;
            if target >= busy_until {
                expected.push((target, 0, expected.len() as u64));
                busy_until = target + 150_000_000;
            }
            target += following;
        }
        assert!(
            attempts > 3,
            "fixture must actually skip at least one arrival"
        );
        assert_eq!(
            delayed_rate_dispatches(1, 150_000_000, None, None, ArrivalPattern::Poisson),
            expected,
        );
    }

    #[test]
    fn a_final_session_target_drains_without_waiting_for_another_rate_tick() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
        let (mut issuer, mut source, ends) =
            controller_on(1, CorpusConversationCursor::uniform(16, 1), injected);
        aiperf_core::clock::drive_sim_body(clock.clone(), async move {
            for end in ends {
                tokio::task::spawn_local(scripted_worker_group(
                    0,
                    end,
                    Answer::Return(CreditReturnKind::Normal),
                    log.clone(),
                ));
            }
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .unwrap();
            issuer
                .run(
                    &mut source,
                    &[IssuerPhase {
                        full_pass: None,
                        requests: None,
                        sessions: Some(1),
                        rate_per_sec: Some(1.0),
                        ..IssuerPhase::default()
                    }],
                )
                .await
                .unwrap();
        });
        assert_eq!(clock.now_ns(), 1_000_000_000);
    }

    /// A session the cursor retires early must not leave the issuer waiting for
    /// another arrival tick.
    ///
    /// Truncation retirement and worker loss are the settlements that end a
    /// conversation before its final turn; an ordinary failed or cancelled turn
    /// continues its session (see
    /// `a_non_normal_return_still_sends_the_sessions_remaining_turn`), so only
    /// these two shapes abandon an open session.
    #[test]
    fn abandoned_rate_sessions_interrupt_an_outstanding_hourly_arrival_wait() {
        for (kind, end_conversation_on_truncation) in [
            (CreditReturnKind::Normal, true),
            (CreditReturnKind::WorkerLoss, false),
        ] {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
            let observed = log.clone();
            let (mut issuer, mut source, ends) =
                controller_on(1, CorpusConversationCursor::uniform(16, 2), clock.clone());
            let worker_clock = clock.clone();
            aiperf_core::clock::drive_sim_body(clock.clone(), async move {
                let mut lane = ends.into_iter().next().unwrap();
                tokio::task::spawn_local(async move {
                    lane.send(&WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(0),
                        worker_slots: 2,
                        at: Tick(0),
                    })
                    .await
                    .unwrap();
                    while let Some(frame) = WorkerGroupCreditClient::recv(&mut lane).await.unwrap()
                    {
                        if let ControllerCreditCommand::Credit(dispatch) = frame.command {
                            observed.borrow_mut().push((0, *dispatch.clone()));
                            // The issuer has already parked on its next hourly tick.
                            worker_clock.clone().sleep(1_000_000_000).await;
                            lane.send(&WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                worker: worker_group_worker_id(0),
                                credit: dispatch.credit,
                                kind,
                                at: Tick(0),
                                context_overflow: false,
                                end_conversation_on_truncation,
                                completion_error:
                                    aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                            }))
                            .await
                            .unwrap();
                        }
                    }
                });
                issuer
                    .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                    .await
                    .unwrap();
                let outcome = issuer
                    .run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: None,
                            sessions: Some(1),
                            rate_per_sec: Some(1.0 / 3600.0),
                            ..IssuerPhase::default()
                        }],
                    )
                    .await
                    .unwrap();
                assert_eq!(outcome.issued, 1);
                assert_eq!(outcome.settled(), 1);
            });
            assert_eq!(log.borrow().len(), 1);
            assert_eq!(
                clock.now_ns(),
                3_601_000_000_000,
                "{kind:?} must not wait another hour"
            );
        }
    }

    /// At the controller boundary, a non-normal return releases the
    /// session's remaining turn, so the run issues the full authored request
    /// count instead of stopping at the failure.
    ///
    /// Python's `RequestRateStrategy.handle_credit_return` ignores the error it
    /// is handed, and the fixed-schedule strategy does the same, so a two-turn
    /// conversation sends both turns even when the first one fails.
    #[test]
    fn a_non_normal_return_still_sends_the_sessions_remaining_turn() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
        let observed = log.clone();
        let (mut issuer, mut source, ends) =
            controller_on(1, CorpusConversationCursor::uniform(16, 2), clock.clone());
        aiperf_core::clock::drive_sim_body(clock, async move {
            for end in ends {
                tokio::task::spawn_local(scripted_worker_group(
                    0,
                    end,
                    Answer::Return(CreditReturnKind::Failed),
                    observed.clone(),
                ));
            }
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .unwrap();
            let outcome = issuer
                .run(
                    &mut source,
                    &[IssuerPhase {
                        requests: None,
                        sessions: Some(1),
                        rate_per_sec: Some(10.0),
                        ..IssuerPhase::default()
                    }],
                )
                .await
                .unwrap();
            assert_eq!(
                outcome.issued, 2,
                "both authored turns of the failed session are sent"
            );
            assert_eq!(outcome.settled(), 2);
        });
        let turns: Vec<u32> = log
            .borrow()
            .iter()
            .map(|(_, dispatch)| dispatch.turn_index)
            .collect();
        assert_eq!(turns, vec![0, 1], "the failed turn releases its successor");
    }

    /// A credit the worker refused before issuing it parked no continuation,
    /// so the controller ends the session instead of releasing a second turn
    /// that the worker would refuse with "no parked continuation" in turn.
    #[test]
    fn a_refusal_before_issue_ends_the_session_without_releasing_its_next_turn() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
        let observed = log.clone();
        let (mut issuer, mut source, ends) =
            controller_on(1, CorpusConversationCursor::uniform(16, 3), clock.clone());
        aiperf_core::clock::drive_sim_body(clock, async move {
            for end in ends {
                tokio::task::spawn_local(scripted_worker_group(
                    0,
                    end,
                    Answer::RefuseBeforeIssue,
                    observed.clone(),
                ));
            }
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .unwrap();
            let outcome = issuer
                .run(
                    &mut source,
                    &[IssuerPhase {
                        requests: None,
                        sessions: Some(1),
                        rate_per_sec: Some(10.0),
                        ..IssuerPhase::default()
                    }],
                )
                .await
                .unwrap();
            assert_eq!(
                outcome.issued, 1,
                "only the refused first turn is sent; its successor has nothing parked"
            );
            assert_eq!(outcome.settled(), 1);
        });
        let turns: Vec<u32> = log
            .borrow()
            .iter()
            .map(|(_, dispatch)| dispatch.turn_index)
            .collect();
        assert_eq!(turns, vec![0]);
    }

    /// A request-bounded phase that stops mid-conversation leaves a released
    /// continuation behind. The next phase discards it and must also release
    /// that session's router binding, or the abandoned session keeps charging
    /// its worker group and skews placement for the rest of the run.
    #[test]
    fn a_new_phase_releases_the_router_binding_of_a_discarded_continuation() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
        let observed = log.clone();
        let (mut issuer, mut source, ends) =
            controller_on(1, CorpusConversationCursor::uniform(16, 2), clock.clone());
        aiperf_core::clock::drive_sim_body(clock, async move {
            for end in ends {
                tokio::task::spawn_local(scripted_worker_group(
                    0,
                    end,
                    Answer::Return(CreditReturnKind::Normal),
                    observed.clone(),
                ));
            }
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .unwrap();
            let one_request = IssuerPhase {
                requests: Some(1),
                rate_per_sec: Some(10.0),
                ..IssuerPhase::default()
            };
            issuer
                .run(&mut source, &[one_request.clone(), one_request])
                .await
                .unwrap();
            let sessions: Vec<_> = log
                .borrow()
                .iter()
                .map(|(_, dispatch)| (dispatch.x_correlation_id.clone(), dispatch.turn_index))
                .collect();
            assert_eq!(sessions.len(), 2);
            assert_eq!(sessions[0].1, 0);
            assert_eq!(
                sessions[1].1, 0,
                "the second phase starts a fresh root, not the first phase's continuation"
            );
            assert_ne!(sessions[0].0, sessions[1].0);
            assert_eq!(
                issuer.dispatcher.router().placement_of(&sessions[0].0),
                None,
                "the abandoned session kept its sticky root"
            );
            assert_eq!(
                issuer.dispatcher.router().active_sessions(0).unwrap(),
                1,
                "only the live second-phase session charges the worker group"
            );
        });
    }

    #[test]
    fn a_multiturn_session_quota_retains_the_oracles_unused_lookahead_draw() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
        let observed = log.clone();
        let (mut issuer, mut source, ends) = controller_on(
            1,
            CorpusConversationCursor::with_turn_counts(vec![2, 1, 1]),
            clock.clone(),
        );
        aiperf_core::clock::drive_sim_body(clock, async move {
            for end in ends {
                tokio::task::spawn_local(scripted_worker_group(
                    0,
                    end,
                    Answer::Return(CreditReturnKind::Normal),
                    observed.clone(),
                ));
            }
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .unwrap();
            issuer
                .run(
                    &mut source,
                    &[
                        IssuerPhase {
                            full_pass: None,
                            requests: None,
                            sessions: Some(1),
                            rate_per_sec: Some(10.0),
                            ..IssuerPhase::default()
                        },
                        IssuerPhase {
                            full_pass: None,
                            requests: Some(1),
                            rate_per_sec: Some(10.0),
                            ..IssuerPhase::default()
                        },
                    ],
                )
                .await
                .unwrap();
        });
        let positions: Vec<_> = log
            .borrow()
            .iter()
            .map(|(_, dispatch)| (dispatch.conversation_index, dispatch.turn_index))
            .collect();
        assert_eq!(positions, vec![(0, 0), (0, 1), (2, 0)]);
    }

    #[test]
    fn rate_tick_prioritizes_a_continuation_released_during_pacing() {
        assert_eq!(
            delayed_rate_dispatches(2, 50_000_000, None, None, ArrivalPattern::Constant),
            vec![
                (100_000_000, 0, 0),
                (200_000_000, 1, 1),
                (300_000_000, 0, 2),
            ]
        );
    }

    #[test]
    fn rate_session_quota_keeps_consuming_ticks_until_a_continuation_is_ready() {
        assert_eq!(
            delayed_rate_dispatches(2, 450_000_000, None, Some(1), ArrivalPattern::Constant),
            vec![(100_000_000, 0, 0), (600_000_000, 1, 1)],
        );
    }

    #[test]
    fn final_rate_root_does_not_steal_the_next_phases_corpus_draw() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
        let recorded = log.clone();
        let (mut issuer, mut source, ends) =
            controller_on(1, CorpusConversationCursor::uniform(16, 1), clock.clone());
        aiperf_core::clock::drive_sim_body(clock, async move {
            for end in ends {
                tokio::task::spawn_local(scripted_worker_group(
                    0,
                    end,
                    Answer::Return(CreditReturnKind::Normal),
                    recorded.clone(),
                ));
            }
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .unwrap();
            issuer
                .run(
                    &mut source,
                    &[
                        IssuerPhase {
                            full_pass: None,
                            requests: Some(1),
                            rate_per_sec: Some(10.0),
                            ..IssuerPhase::default()
                        },
                        IssuerPhase {
                            full_pass: None,
                            requests: Some(1),
                            rate_per_sec: Some(10.0),
                            ..IssuerPhase::default()
                        },
                    ],
                )
                .await
                .unwrap();
        });
        let positions: Vec<_> = log
            .borrow()
            .iter()
            .map(|(_, dispatch)| dispatch.conversation_index)
            .collect();
        assert_eq!(positions, vec![0, 1]);
    }

    #[test]
    fn selected_rate_continuation_waits_for_prefill_without_spending_more_ticks() {
        use super::super::transport::{WorkerGroupCommandStream, WorkerGroupEventSink};
        use futures::{FutureExt, StreamExt, stream::FuturesUnordered};
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        let times = Rc::new(RefCell::new(Vec::new()));
        let observed = times.clone();
        let (mut issuer, mut source, mut ends) = controller_on(
            1,
            CorpusConversationCursor::with_turn_counts(vec![2, 1, 1]),
            injected.clone(),
        );
        aiperf_core::clock::drive_sim_body(clock, async move {
            let (mut commands, mut events) = ends.pop().unwrap().split();
            let worker_clock = injected.clone();
            tokio::task::spawn_local(async move {
                events
                    .send(&WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(0),
                        worker_slots: 4,
                        at: Tick(0),
                    })
                    .await
                    .unwrap();
                let mut replies = FuturesUnordered::new();
                loop {
                    tokio::select! {
                        frame = commands.recv() => {
                            let Some(frame) = frame.unwrap() else { break };
                            if let ControllerCreditCommand::Credit(dispatch) = frame.command {
                                observed.borrow_mut().push((worker_clock.now_ns(), dispatch.turn_index));
                                let (first_token_ns, terminal_ns) = match dispatch.dispatch_ordinal {
                                    0 => (10_000_000, 150_000_000),
                                    1 => (350_000_000, 450_000_000),
                                    2 => (0, 50_000_000),
                                    other => panic!("unexpected credit {other}"),
                                };
                                for (delay, is_terminal) in [(first_token_ns, false), (terminal_ns, true)] {
                                    let clock = worker_clock.clone();
                                    let credit = dispatch.credit;
                                    replies.push(async move {
                                        clock.sleep(delay).await;
                                        if is_terminal {
                                            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                                worker: worker_group_worker_id(0), credit,
                                                kind: CreditReturnKind::Normal, at: Tick(0),
                                                context_overflow: false,
                                                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                                                end_conversation_on_truncation: false,
                                            })
                                        } else {
                                            WorkerGroupCreditEvent::FirstToken(aiperf_workloads::routing::events::CreditHeartbeatEvent {
                                                worker: worker_group_worker_id(0), credit, at: Tick(0),
                                            })
                                        }
                                    }.boxed_local());
                                }
                            }
                        }
                        Some(event) = replies.next(), if !replies.is_empty() => {
                            events.send(&event).await.unwrap();
                        }
                    }
                }
            });
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .unwrap();
            issuer
                .run(
                    &mut source,
                    &[IssuerPhase {
                        full_pass: None,
                        requests: Some(3),
                        concurrency: None,
                        prefill_concurrency: Some(1),
                        rate_per_sec: Some(10.0),
                        ..IssuerPhase::default()
                    }],
                )
                .await
                .unwrap();
        });
        assert_eq!(
            *times.borrow(),
            vec![(100_000_000, 0), (200_000_000, 0), (550_000_000, 1)]
        );
    }

    #[test]
    fn rate_root_lookahead_does_not_consume_released_continuations() {
        let mut cursor = CorpusConversationCursor::uniform(16, 2);
        let first = cursor.next_new_session().unwrap().unwrap();
        cursor.on_settled(&first, CreditReturnKind::Normal);
        let next = cursor.next_new_session().unwrap().unwrap();
        assert_eq!(next.conversation_index, 1);
        assert_eq!(next.turn_index, 0);
        let continuation = cursor
            .next_credit(CursorAdmission {
                new_sessions: false,
            })
            .unwrap()
            .unwrap();
        assert_eq!(continuation.x_correlation_id, first.x_correlation_id);
        assert_eq!(continuation.turn_index, 1);
        assert!(
            cursor
                .next_credit(CursorAdmission {
                    new_sessions: false
                })
                .unwrap()
                .is_none()
        );
    }

    /// Virtual dispatch instants, relative to phase start, for one phase driven
    /// to completion under a [`SimClock`].
    fn dispatch_offsets_under_sim(phase: IssuerPhase) -> Vec<i64> {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        let times: Rc<RefCell<Vec<i64>>> = Rc::new(RefCell::new(Vec::new()));
        let (mut issuer, mut source, ends) = controller_on(
            1,
            CorpusConversationCursor::uniform(4_096, 1),
            injected.clone(),
        );
        let recorded = times.clone();
        aiperf_core::clock::drive_sim_body(clock.clone(), async move {
            for (worker_group_id, end) in ends.into_iter().enumerate() {
                tokio::task::spawn_local(timed_worker_group(
                    worker_group_id as u32,
                    end,
                    injected.clone(),
                    recorded.clone(),
                ));
            }
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .expect("registers");
            let start_ns = injected.now_ns();
            issuer
                .run(&mut source, &[phase])
                .await
                .expect("the phase completes");
            for time in recorded.borrow_mut().iter_mut() {
                *time -= start_ns;
            }
        });
        times.borrow().clone()
    }

    /// Virtual dispatch instants, relative to phase start, for one phase run
    /// for exactly `run_for_ns` of virtual time against held worker groups:
    /// two for user-centric phases, otherwise one. No credit ever returns.
    ///
    /// The phase is deliberately abandoned rather than driven to completion:
    /// nothing it issues ever terminates, so the only thing that can admit the
    /// next credit is an admission cap rising. That makes the recorded instants
    /// a direct readout of the cap's trajectory.
    fn held_dispatch_offsets_under_sim(phase: IssuerPhase, run_for_ns: i64) -> Vec<i64> {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        let times: Rc<RefCell<Vec<i64>>> = Rc::new(RefCell::new(Vec::new()));
        let worker_groups = if phase.user_centric.is_some() { 2 } else { 1 };
        let turns = if phase.user_centric.is_some() { 3 } else { 1 };
        let (issuer, mut source, ends) = controller_on(
            worker_groups,
            CorpusConversationCursor::uniform(4_096, turns),
            injected.clone(),
        );
        let mut issuer = if phase.user_centric.is_some() {
            issuer.with_corpus(ControllerCorpus::in_order(CorpusTurnCounts::uniform(
                4_096, turns,
            )))
        } else {
            issuer
        };
        let recorded = times.clone();
        aiperf_core::clock::drive_sim_body(clock.clone(), async move {
            for (worker_group_id, end) in ends.into_iter().enumerate() {
                tokio::task::spawn_local(timed_worker_group_answering(
                    worker_group_id as u32,
                    end,
                    injected.clone(),
                    recorded.clone(),
                    Answer::Hold,
                ));
            }
            issuer
                .await_worker_groups(&mut source, worker_groups, REGISTRATION_DEADLINE_NS)
                .await
                .expect("registers");
            let start_ns = injected.now_ns();
            tokio::select! {
                result = issuer.run_phase(&mut source, 0, &phase) => {
                    panic!("a phase whose credits never return must not complete: {result:?}");
                }
                () = injected.clone().sleep(run_for_ns) => {}
            }
            for time in recorded.borrow_mut().iter_mut() {
                *time -= start_ns;
            }
        });
        times.borrow().clone()
    }

    /// A linear `1 -> 8` concurrency ramp over 700ms steps once per 100ms
    /// (`LinearRamp`'s unit step over a seven-wide range), so with nothing ever
    /// returning the issuer must dispatch exactly one more credit per step.
    ///
    /// Exact virtual offsets rather than a monotonicity claim: a ramp that
    /// ran at the wrong cadence, applied its target immediately, or only took
    /// effect on the next inbound event would all still look "increasing".
    #[test]
    fn a_concurrency_ramp_admits_exactly_one_more_credit_per_step() {
        let offsets = held_dispatch_offsets_under_sim(
            IssuerPhase {
                full_pass: None,
                requests: Some(64),
                concurrency: Some(8),
                concurrency_ramp: Some(IssuerRamp {
                    duration_seconds: 0.7,
                    curve: RampCurve::Linear,
                    rng_root: RngRoot::new(Some(1)),
                }),
                ..IssuerPhase::default()
            },
            350_000_000,
        );
        assert_eq!(
            offsets,
            vec![0, 100_000_000, 200_000_000, 300_000_000],
            "cap 1 at phase start, then one more credit admitted every 100ms"
        );
    }

    /// The prefill gate ramps on the same mechanism over its own cap. Credits
    /// that never report a first token stay in the prefill set, so the ramped
    /// `prefill_concurrency` is the only thing admitting them.
    #[test]
    fn a_prefill_ramp_admits_exactly_one_more_credit_per_step() {
        let offsets = held_dispatch_offsets_under_sim(
            IssuerPhase {
                full_pass: None,
                requests: Some(64),
                prefill_concurrency: Some(8),
                prefill_ramp: Some(IssuerRamp {
                    duration_seconds: 0.7,
                    curve: RampCurve::Linear,
                    rng_root: RngRoot::new(Some(1)),
                }),
                ..IssuerPhase::default()
            },
            250_000_000,
        );
        assert_eq!(offsets, vec![0, 100_000_000, 200_000_000]);
    }

    #[test]
    fn a_user_centric_prefill_ramp_admits_one_credit_per_step_across_worker_groups() {
        let offsets = held_dispatch_offsets_under_sim(
            IssuerPhase {
                full_pass: None,
                requests: Some(64),
                prefill_concurrency: Some(3),
                prefill_ramp: Some(IssuerRamp {
                    duration_seconds: 0.2,
                    curve: RampCurve::Linear,
                    rng_root: RngRoot::new(Some(1)),
                }),
                user_centric: Some(UserCentricShape {
                    users: 8,
                    request_rate: 1_000.0,
                    average_turns: 3,
                }),
                ..IssuerPhase::default()
            },
            250_000_000,
        );
        assert_eq!(
            offsets,
            vec![0, 100_000_000, 200_000_000],
            "the controller-owned population must use the ramped prefill pool across groups"
        );
    }

    /// Ordinary single-group control for the session and prefill cap ramps:
    /// without a ramp, the authored cap admits its whole budget at offset zero.
    #[test]
    fn an_unramped_cap_admits_its_whole_budget_at_phase_start() {
        let offsets = held_dispatch_offsets_under_sim(
            IssuerPhase {
                full_pass: None,
                requests: Some(64),
                concurrency: Some(8),
                ..IssuerPhase::default()
            },
            350_000_000,
        );
        assert_eq!(offsets, vec![0; 8]);
    }

    /// A `constant` phase must keep the exact fixed grid: slot `k` fires at
    /// `k * round(1e9 / rate)`, rounded once.
    #[test]
    fn a_constant_phase_keeps_the_exact_rate_gate_grid() {
        const RATE_PER_SEC: f64 = 300.0;
        const BUDGET: u64 = 12;
        let offsets = dispatch_offsets_under_sim(IssuerPhase {
            full_pass: None,
            requests: Some(BUDGET),
            rate_per_sec: Some(RATE_PER_SEC),
            arrival: ArrivalShape {
                pattern: ArrivalPattern::Constant,
                // A seed a jittered pattern would honour, to prove the constant
                // arm ignores it rather than accidentally drawing.
                rng_root: RngRoot::new(Some(12_345)),
                ..ArrivalShape::default()
            },
            ..IssuerPhase::default()
        });
        let interval_ns = (1e9 / RATE_PER_SEC).round() as i64;
        let expected: Vec<i64> = (1..=BUDGET as i64).map(|k| k * interval_ns).collect();
        assert_eq!(
            offsets, expected,
            "ordinary rate arrivals start one interval after phase start"
        );
    }

    /// A `poisson` phase must actually draw its
    /// inter-arrival times rather than run the fixed grid at the same mean.
    #[test]
    fn a_poisson_phase_draws_a_renewal_process_rather_than_the_fixed_grid() {
        const RATE_PER_SEC: f64 = 200.0;
        const BUDGET: u64 = 400;
        let phase = IssuerPhase {
            full_pass: None,
            requests: Some(BUDGET),
            rate_per_sec: Some(RATE_PER_SEC),
            arrival: ArrivalShape {
                pattern: ArrivalPattern::Poisson,
                smoothness: None,
                rng_root: RngRoot::new(Some(7)),
            },
            ..IssuerPhase::default()
        };
        let offsets = dispatch_offsets_under_sim(phase);
        assert_eq!(offsets.len(), BUDGET as usize);

        let intervals: Vec<i64> = std::iter::once(offsets[0])
            .chain(offsets.windows(2).map(|pair| pair[1] - pair[0]))
            .collect();
        let grid_ns = (1e9 / RATE_PER_SEC).round() as i64;
        assert!(
            intervals.iter().any(|interval| *interval != grid_ns),
            "a poisson phase that lands on the fixed grid is the bug this closes"
        );
        // Exponential inter-arrivals have standard deviation equal to their
        // mean, so a genuinely-drawn sample spans well over an order of
        // magnitude; the fixed grid spans exactly zero.
        let smallest = intervals.iter().min().copied().expect("a sample");
        let largest = intervals.iter().max().copied().expect("a sample");
        assert!(
            largest > smallest * 8,
            "inter-arrivals {smallest}..{largest} ns show no real dispersion"
        );
        // The mean is still the authored one. 400 exponential draws put the
        // sample mean within a few percent of 1/rate with overwhelming
        // probability, and the seed is fixed so this is not a coin flip.
        let mean_ns = intervals.iter().sum::<i64>() as f64 / intervals.len() as f64;
        let expected_ns = 1e9 / RATE_PER_SEC;
        assert!(
            (mean_ns - expected_ns).abs() < expected_ns * 0.2,
            "mean inter-arrival {mean_ns} ns is not the authored {expected_ns} ns"
        );
    }

    #[test]
    fn clustered_controller_routes_one_seeded_factory_sequence_across_worker_groups() {
        use aiperf_core::rng::{RuntimeRngBackend, with_runtime_rng_backend};

        with_runtime_rng_backend(RuntimeRngBackend::Python, || {
            for pattern in [
                ArrivalPattern::NeymanScott {
                    cluster_size: 3.5,
                    cluster_span: 0.75,
                },
                ArrivalPattern::BartlettLewis {
                    cluster_size: 4.5,
                    cluster_span: 0.5,
                },
                ArrivalPattern::Cox {
                    intensity_shape: 0.5,
                    intensity_interval: 0.125,
                },
            ] {
                const BUDGET: u64 = 24;
                let root = RngRoot::new(Some(7));
                let mut reference =
                    make_interval_generator(pattern, Some(20.0), None, root).unwrap();
                let mut target = 0_i64;
                let expected: Vec<_> = (0..BUDGET)
                    .map(|_| {
                        target = target.saturating_add(reference.next_interval_ns());
                        target
                    })
                    .collect();
                for worker_groups in [1, 3] {
                    let clock = Rc::new(aiperf_core::clock::SimClock::new());
                    let injected: Rc<dyn Clock> = clock.clone();
                    let times: Vec<_> = (0..worker_groups)
                        .map(|_| Rc::new(RefCell::new(Vec::<i64>::new())))
                        .collect();
                    let recorded = times.clone();
                    let (mut issuer, mut source, ends) = controller_on(
                        worker_groups,
                        CorpusConversationCursor::uniform(64, 1),
                        injected.clone(),
                    );
                    aiperf_core::clock::drive_sim_body(clock, async move {
                        for (group, end) in ends.into_iter().enumerate() {
                            tokio::task::spawn_local(timed_worker_group(
                                group as u32,
                                end,
                                injected.clone(),
                                recorded[group].clone(),
                            ));
                        }
                        issuer
                            .await_worker_groups(
                                &mut source,
                                worker_groups,
                                REGISTRATION_DEADLINE_NS,
                            )
                            .await
                            .unwrap();
                        let start = injected.now_ns();
                        issuer
                            .run(
                                &mut source,
                                &[IssuerPhase {
                                    requests: Some(BUDGET),
                                    full_pass: None,
                                    rate_per_sec: Some(20.0),
                                    arrival: ArrivalShape {
                                        pattern,
                                        smoothness: None,
                                        rng_root: root,
                                    },
                                    ..IssuerPhase::default()
                                }],
                            )
                            .await
                            .unwrap();
                        for group in &recorded {
                            for at in group.borrow_mut().iter_mut() {
                                *at -= start;
                            }
                        }
                    });
                    assert!(
                        times.iter().all(|group| !group.borrow().is_empty()),
                        "all {worker_groups} groups must receive credits for {pattern:?}"
                    );
                    let mut actual: Vec<_> = times
                        .iter()
                        .flat_map(|group| group.borrow().clone())
                        .collect();
                    actual.sort_unstable();
                    assert_eq!(
                        actual, expected,
                        "{pattern:?}, groups={worker_groups}: routing must not split or redraw the arrival process"
                    );
                }
            }
        });
    }

    #[test]
    fn clustered_controller_rate_series_updates_the_factory_generator() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        aiperf_core::clock::drive_sim_body(clock, async move {
            for pattern in [
                ArrivalPattern::NeymanScott {
                    cluster_size: 3.5,
                    cluster_span: 0.75,
                },
                ArrivalPattern::BartlettLewis {
                    cluster_size: 4.5,
                    cluster_span: 0.5,
                },
                ArrivalPattern::Cox {
                    intensity_shape: 0.5,
                    intensity_interval: 0.125,
                },
            ] {
                let phase = IssuerPhase {
                    rate_per_sec: Some(4.0),
                    arrival: ArrivalShape {
                        pattern,
                        ..ArrivalShape::default()
                    },
                    rate_series: Some(RateSeriesSchedule::new([(0.0, 4.0), (0.2, 8.0)]).unwrap()),
                    ..IssuerPhase::default()
                };
                let intervals = PhasePacer::for_phase(&phase)
                    .unwrap()
                    .intervals()
                    .expect("clustered phase owns a sampled pacer");
                let mut changes = intervals.borrow().rate_changes().unwrap();
                let actuators = PhaseActuators::start(
                    &phase,
                    &injected,
                    None,
                    Some(intervals.clone()),
                    None,
                    None,
                )
                .unwrap();
                injected.clone().sleep(250_000_000).await;
                assert_eq!(intervals.borrow().rate(), 8.0, "{pattern:?}");
                assert!(changes.has_changed().unwrap(), "{pattern:?}");
                changes.borrow_and_update();
                assert!(intervals.borrow_mut().next_interval_ns() >= 0);
                drop(actuators);
            }
        });
    }

    /// Gamma's `smoothness` must reach the generator: at `smoothness > 1` the
    /// process is measurably smoother than the Poisson-equivalent default,
    /// which is exactly the field admission must not discard.
    #[test]
    fn gamma_smoothness_changes_the_arrival_process() {
        const RATE_PER_SEC: f64 = 200.0;
        const BUDGET: u64 = 400;
        let dispersion = |smoothness: Option<f64>| {
            let offsets = dispatch_offsets_under_sim(IssuerPhase {
                full_pass: None,
                requests: Some(BUDGET),
                rate_per_sec: Some(RATE_PER_SEC),
                arrival: ArrivalShape {
                    pattern: ArrivalPattern::Gamma,
                    smoothness,
                    rng_root: RngRoot::new(Some(11)),
                },
                ..IssuerPhase::default()
            });
            let intervals: Vec<f64> = std::iter::once(offsets[0])
                .chain(offsets.windows(2).map(|pair| pair[1] - pair[0]))
                .map(|interval| interval as f64)
                .collect();
            let mean = intervals.iter().sum::<f64>() / intervals.len() as f64;
            let variance = intervals
                .iter()
                .map(|interval| (interval - mean).powi(2))
                .sum::<f64>()
                / intervals.len() as f64;
            variance.sqrt() / mean
        };
        let poisson_equivalent = dispersion(None);
        let smooth = dispersion(Some(16.0));
        assert!(
            smooth < poisson_equivalent * 0.6,
            "smoothness 16 gave coefficient of variation {smooth}, no smoother than the \
             default {poisson_equivalent}"
        );
    }

    /// The seed is the reproducibility contract: the single issuer is the only
    /// place in a distributed run where one coherent arrival sample path can
    /// exist, so the same authored run must replay it exactly.
    #[test]
    fn a_jittered_phase_is_byte_identical_across_runs_at_the_same_seed() {
        let phase = |seed: u64| IssuerPhase {
            full_pass: None,
            requests: Some(64),
            rate_per_sec: Some(150.0),
            arrival: ArrivalShape {
                pattern: ArrivalPattern::Gamma,
                smoothness: Some(0.5),
                rng_root: RngRoot::new(Some(seed)),
            },
            ..IssuerPhase::default()
        };
        let first = dispatch_offsets_under_sim(phase(4_242));
        assert_eq!(
            first,
            dispatch_offsets_under_sim(phase(4_242)),
            "the same seed must replay the same virtual dispatch schedule exactly"
        );
        assert_ne!(
            first,
            dispatch_offsets_under_sim(phase(4_243)),
            "a different seed must draw a different sample path"
        );
    }

    /// A phase's actuator tasks must die with the phase. A tokio
    /// [`JoinHandle`](tokio::task::JoinHandle) detaches rather than aborts on
    /// drop, so without `PhaseActuators`'s explicit [`Drop`] every phase
    /// would leave its drivers running for the rest of the run.
    #[test]
    fn dropping_a_phases_actuators_stops_every_driver() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        aiperf_core::clock::drive_sim_body(clock.clone(), async move {
            let phase = IssuerPhase {
                full_pass: None,
                concurrency: Some(20),
                rate_per_sec: Some(10.0),
                arrival: ArrivalShape {
                    pattern: ArrivalPattern::Poisson,
                    ..ArrivalShape::default()
                },
                concurrency_ramp: Some(IssuerRamp {
                    duration_seconds: 2.0,
                    curve: RampCurve::Linear,
                    rng_root: RngRoot::new(Some(1)),
                }),
                rate_series: Some(RateSeriesSchedule::new([(0.0, 5.0), (2.0, 50.0)]).unwrap()),
                ..IssuerPhase::default()
            };
            let intervals = PhasePacer::for_phase(&phase)
                .unwrap()
                .intervals()
                .expect("a poisson phase paces against a renewal generator");
            let actuators =
                PhaseActuators::start(&phase, &injected, None, Some(intervals.clone()), None, None)
                    .expect("the actuators start");
            let cap = actuators.concurrency.clone();

            injected.clone().sleep(300_000_000).await;
            let cap_at_drop = cap.get();
            let rate_at_drop = intervals.borrow().rate();
            assert!(
                cap_at_drop.is_some_and(|cap| (1..20).contains(&cap)),
                "the ramp must be mid-flight at the drop: {cap_at_drop:?}"
            );
            drop(actuators);

            injected.clone().sleep(5_000_000_000).await;
            assert_eq!(cap.get(), cap_at_drop, "an aborted ramp must stop writing");
            assert_eq!(
                intervals.borrow().rate(),
                rate_at_drop,
                "an aborted rate series must stop writing"
            );
        });
    }

    #[test]
    fn completed_valid_rate_series_gamma_failure_is_reported_at_phase_exit() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        aiperf_core::clock::drive_sim_body(clock, async move {
            let phase = IssuerPhase {
                full_pass: None,
                rate_per_sec: Some(10.0),
                arrival: ArrivalShape {
                    pattern: ArrivalPattern::Gamma,
                    smoothness: Some(2.0),
                    ..ArrivalShape::default()
                },
                rate_series: Some(
                    RateSeriesSchedule::new([(0.0, 10.0), (0.1, f64::MAX)])
                        .expect("finite positive control points pass construction validation"),
                ),
                ..IssuerPhase::default()
            };
            let intervals = PhasePacer::for_phase(&phase).unwrap().intervals().unwrap();
            let rate_changes = intervals
                .borrow()
                .rate_changes()
                .expect("Gamma publishes rate changes");
            let mut actuators =
                PhaseActuators::start(&phase, &injected, None, Some(intervals.clone()), None, None)
                    .unwrap();
            injected.sleep(200_000_000).await;
            let error = actuators.finish_rate_actuators().await.unwrap_err();
            assert!(
                matches!(&error, CreditIssuerError::Actuator(message) if message.contains("invalid scale")),
                "{error:?}"
            );
            assert_eq!(intervals.borrow().rate(), 10.0);
            assert!(
                !rate_changes.has_changed().unwrap(),
                "the rejected update must retain the prior rate and revision"
            );
        });
    }

    #[test]
    fn tiny_constant_rate_saturates_on_fixed_and_renewal_pacers() {
        let mut phase = IssuerPhase {
            full_pass: None,
            rate_per_sec: Some(1e-310),
            ..IssuerPhase::default()
        };
        let mut fixed = PhasePacer::for_phase(&phase).unwrap();
        assert_eq!(fixed.fire_ns(0, 1), Some(i64::MAX));

        phase.rate_series = Some(RateSeriesSchedule::new([(0.0, 1e-310), (1.0, 1e-310)]).unwrap());
        let mut renewal = PhasePacer::for_phase(&phase).unwrap();
        assert_eq!(renewal.fire_ns(0, 0), Some(i64::MAX));
    }

    /// Successive inter-arrival gaps for a completed phase.
    fn gaps(offsets: &[i64]) -> Vec<i64> {
        offsets.windows(2).map(|pair| pair[1] - pair[0]).collect()
    }

    #[test]
    fn controller_rate_wake_consumes_the_initial_series_replacement_draw() {
        for pattern in [ArrivalPattern::Poisson, ArrivalPattern::Gamma] {
            let mut reference =
                make_interval_generator(pattern, Some(5_000.0), Some(2.0), RngRoot::new(Some(7)))
                    .unwrap();
            let draw1 = reference.next_interval_ns();
            let draw2 = reference.next_interval_ns();
            let draw3 = reference.next_interval_ns();
            let first = draw1.min(draw2);
            let second = first.saturating_add(draw3);
            assert!(second < 100_000_000, "both arrivals precede a series tick");
            let offsets = dispatch_offsets_under_sim(IssuerPhase {
                full_pass: None,
                requests: Some(2),
                rate_per_sec: Some(10_000.0),
                arrival: ArrivalShape {
                    pattern,
                    smoothness: Some(2.0),
                    rng_root: RngRoot::new(Some(7)),
                },
                rate_series: Some(
                    RateSeriesSchedule::new([(0.0, 5_000.0), (1.0, 5_000.0)]).unwrap(),
                ),
                ..IssuerPhase::default()
            });
            assert_eq!(
                offsets,
                vec![first, second],
                "initial series assignment must consume a replacement draw: {pattern:?}"
            );
            assert_ne!(
                offsets,
                vec![draw1, draw1.saturating_add(draw2)],
                "the pre-subscription schedule skips the replacement draw: {pattern:?}"
            );
        }
    }

    #[test]
    fn controller_rate_wake_retargets_series_and_preserves_renewal_offsets() {
        let offsets = dispatch_offsets_under_sim(IssuerPhase {
            full_pass: None,
            requests: Some(3),
            rate_per_sec: Some(1.0),
            arrival: ArrivalShape {
                pattern: ArrivalPattern::Constant,
                ..ArrivalShape::default()
            },
            rate_series: Some(RateSeriesSchedule::new([(0.0, 1.0), (0.1, 100.0)]).unwrap()),
            ..IssuerPhase::default()
        });
        assert_eq!(offsets, vec![110_000_000, 120_000_000, 130_000_000]);
    }

    #[test]
    fn controller_rate_wake_obeys_the_duration_deadline_before_the_next_credit() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        let (mut issuer, mut source, ends) =
            controller_on(1, CorpusConversationCursor::uniform(4, 1), injected.clone());
        let times = Rc::new(RefCell::new(Vec::new()));
        let recorded = times.clone();
        aiperf_core::clock::drive_sim_body(clock.clone(), async move {
            for end in ends {
                tokio::task::spawn_local(timed_worker_group(
                    0,
                    end,
                    injected.clone(),
                    recorded.clone(),
                ));
            }
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .unwrap();
            let start = injected.now_ns();
            issuer
                .run(
                    &mut source,
                    &[IssuerPhase {
                        full_pass: None,
                        duration_ns: Some(105_000_000),
                        rate_per_sec: Some(1.0),
                        arrival: ArrivalShape {
                            pattern: ArrivalPattern::Constant,
                            ..ArrivalShape::default()
                        },
                        rate_series: Some(
                            RateSeriesSchedule::new([(0.0, 1.0), (0.1, 100.0)]).unwrap(),
                        ),
                        ..IssuerPhase::default()
                    }],
                )
                .await
                .unwrap();
            assert_eq!(injected.now_ns() - start, 105_000_000);
            assert!(issuer.in_flight.is_empty());
        });
        assert!(times.borrow().is_empty());
    }

    #[test]
    fn controller_fixed_grid_completes_at_a_deadline_between_ticks() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn Clock> = clock.clone();
        let (mut issuer, mut source, ends) =
            controller_on(1, CorpusConversationCursor::uniform(4, 1), injected.clone());
        let times = Rc::new(RefCell::new(Vec::new()));
        let recorded = times.clone();
        aiperf_core::clock::drive_sim_body(clock, async move {
            for end in ends {
                tokio::task::spawn_local(timed_worker_group(
                    0,
                    end,
                    injected.clone(),
                    recorded.clone(),
                ));
            }
            issuer
                .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                .await
                .unwrap();
            let start = injected.now_ns();
            issuer
                .run(
                    &mut source,
                    &[IssuerPhase {
                        full_pass: None,
                        duration_ns: Some(1_500_000_000),
                        rate_per_sec: Some(1.0),
                        arrival: ArrivalShape {
                            pattern: ArrivalPattern::Constant,
                            ..ArrivalShape::default()
                        },
                        ..IssuerPhase::default()
                    }],
                )
                .await
                .unwrap();
            assert_eq!(injected.now_ns() - start, 1_500_000_000);
            assert!(issuer.in_flight.is_empty());
            let offsets: Vec<_> = recorded.borrow().iter().map(|at| at - start).collect();
            assert_eq!(offsets, vec![1_000_000_000]);
        });
    }

    /// A `rate_ramp` must actually widen the early inter-arrival gaps and close
    /// them toward the authored spacing, rather than running the flat grid at
    /// the target rate for the whole phase.
    ///
    /// Asserted against the *same* phase without the ramp, so the claim is a
    /// difference the ramp caused and not a property of the fixture: the
    /// unramped control is the exact `1 / rate` grid, and the ramped run starts
    /// two orders of magnitude slower and converges onto it.
    #[test]
    fn a_rate_ramp_starts_far_below_the_authored_rate_and_converges_onto_it() {
        const RATE_PER_SEC: f64 = 40.0;
        let phase = |rate_ramp| IssuerPhase {
            full_pass: None,
            requests: Some(60),
            rate_per_sec: Some(RATE_PER_SEC),
            arrival: ArrivalShape {
                pattern: ArrivalPattern::Constant,
                ..ArrivalShape::default()
            },
            rate_ramp,
            ..IssuerPhase::default()
        };
        let target_gap_ns = (1e9 / RATE_PER_SEC).round() as i64;

        let flat_offsets = dispatch_offsets_under_sim(phase(None));
        let flat = gaps(&flat_offsets);
        assert_eq!(flat_offsets.first().copied(), Some(target_gap_ns));
        assert!(
            flat.iter().all(|gap| *gap == target_gap_ns),
            "the unramped control must be the exact fixed grid: {flat:?}"
        );

        let ramped_offsets = dispatch_offsets_under_sim(phase(Some(IssuerRamp {
            duration_seconds: 1.0,
            curve: RampCurve::Linear,
            rng_root: RngRoot::new(Some(1)),
        })));
        let ramped = gaps(&ramped_offsets);
        // The first target is 250ms at 4qps. The 100ms update to 7.6qps
        // advances it; the 200ms update cannot postpone that promise.
        assert_eq!(
            ramped_offsets.first().copied(),
            Some(231_578_947),
            "the pending arrival must wake on the ramp update: {ramped_offsets:?}"
        );
        assert!(
            ramped.windows(2).all(|pair| pair[1] <= pair[0] + 1),
            "a rising rate ramp can only narrow the gaps (within the interval \
             generator's one-nanosecond carry): {ramped:?}"
        );
        assert_eq!(
            ramped.last().copied(),
            Some(target_gap_ns),
            "the ramp must reach the authored rate exactly: {ramped:?}"
        );
        assert!(
            ramped_offsets.last() > flat_offsets.last(),
            "the ramped phase must take strictly longer to issue the same budget"
        );
    }

    /// A `rate_ramp` whose budget runs out long before the ramp completes must
    /// still pace from its floor and rise over the phase, never overshooting the
    /// authored rate.
    ///
    /// Mirrors the cross-process e2e
    /// `distributed_centralized_ramps_change_admission_over_the_phase` (48
    /// requests at an authored 48/s with 16s concurrency and rate ramps), whose
    /// wall-clock intervals host load stretches toward a floor. Under the
    /// injected clock the controller's own issue instants are exact, so the
    /// rise is asserted here rather than there.
    #[test]
    fn a_rate_ramp_cut_short_by_its_budget_rises_from_its_floor_without_overshooting() {
        const RATE_PER_SEC: f64 = 48.0;
        const RAMP_SECONDS: f64 = 16.0;
        let ramp = || {
            Some(IssuerRamp {
                duration_seconds: RAMP_SECONDS,
                curve: RampCurve::Linear,
                rng_root: RngRoot::new(Some(1)),
            })
        };
        let offsets = dispatch_offsets_under_sim(IssuerPhase {
            full_pass: None,
            requests: Some(48),
            rate_per_sec: Some(RATE_PER_SEC),
            concurrency: Some(8),
            arrival: ArrivalShape {
                pattern: ArrivalPattern::Constant,
                ..ArrivalShape::default()
            },
            concurrency_ramp: ramp(),
            rate_ramp: ramp(),
            ..IssuerPhase::default()
        });
        assert_eq!(offsets.len(), 48, "the whole budget must issue");
        let gaps = gaps(&offsets);
        let authored_gap_ns = 1e9 / RATE_PER_SEC;

        // The 0.3/s floor promises 3.333s, but each 100ms update may
        // advance it. The earliest candidate is the 500ms linear sample.
        let rate_at_half_second = 0.3 + (RATE_PER_SEC - 0.3) * 0.5 / RAMP_SECONDS;
        let first_target_ns = (0.5 + 1.0 / rate_at_half_second) * 1e9;
        let first = offsets[0] as f64;
        assert!(
            (first - first_target_ns).abs() < 1_000.0,
            "the first credit must consume ramp wakes ({first_target_ns}ns): {offsets:?}"
        );
        assert!(
            gaps.windows(2).all(|pair| pair[1] <= pair[0] + 1),
            "a rising rate ramp can only narrow the gaps (within the interval \
             generator's one-nanosecond carry): {gaps:?}"
        );
        // Following intervals draw at the live ramp value, and pending
        // waits can advance again. A pacer that ignored the ramp after its
        // first draw would keep a constant gap instead of converging.
        let (widest, narrowest) = (gaps[0] as f64, gaps[gaps.len() - 1] as f64);
        assert!(
            narrowest < 0.6 * widest,
            "the gaps must close as the linear ramp rises (last/first ~0.52): first \
             {widest}ns, last {narrowest}ns: {gaps:?}"
        );
        assert!(
            narrowest > 2.0 * authored_gap_ns,
            "a ramp still under half its target when the budget ends must not reach the \
             authored rate: {gaps:?}"
        );
    }

    /// Coauthored pacing keeps the ramp before its delay, then applies the
    /// series' initial rate at handoff, not one series cadence later.
    #[test]
    fn a_coauthored_rate_ramp_hands_off_to_the_initial_series_rate() {
        const HANDOFF_NS: i64 = 1_050_000_000;
        let phase = |rate_series| IssuerPhase {
            full_pass: None,
            requests: Some(40),
            rate_per_sec: Some(40.0),
            arrival: ArrivalShape {
                pattern: ArrivalPattern::Constant,
                ..ArrivalShape::default()
            },
            rate_ramp: Some(IssuerRamp {
                // Keep handoff off the ramp's 100ms tick grid, so the
                // initial series application is observed before the ramp's
                // final tick rather than depending on equal-deadline order.
                duration_seconds: 1.05,
                curve: RampCurve::Linear,
                rng_root: RngRoot::new(Some(1)),
            }),
            rate_series,
            ..IssuerPhase::default()
        };
        let ramp_only = dispatch_offsets_under_sim(phase(None));
        let coauthored = || {
            dispatch_offsets_under_sim(phase(Some(
                RateSeriesSchedule::new([(0.0, 2.0), (1.0, 2.0)]).unwrap(),
            )))
        };
        let offsets = coauthored();
        assert_eq!(offsets.len(), 40, "the whole budget must issue");
        assert_eq!(
            offsets[0], 237_812_500,
            "the 100ms update retargets to 100ms + 1 / (r0 + (40-r0)*0.1/1.05)"
        );
        let handoff = offsets.partition_point(|at| *at < HANDOFF_NS);
        assert!(handoff > 1, "dispatches must exercise the pre-delay ramp");
        // The slow series handoff cannot postpone the pending ramp target.
        // Its following draw uses 2qps until the trailing ramp write at 1.1s
        // retargets it to 1.1s + 1/40s. The series reasserts 2qps at 1.15s;
        // after the retained earlier target, following gaps settle to 500ms.
        assert_eq!(offsets[..=handoff], ramp_only[..=handoff]);
        assert!(
            offsets[handoff] < 1_100_000_000,
            "the first post-handoff draw must precede the ramp's final target write at 1.1s"
        );
        let trailing_ramp = offsets.partition_point(|at| *at < 1_100_000_000);
        assert_eq!(offsets[trailing_ramp], 1_125_000_000);
        let settled = offsets.partition_point(|at| *at < 1_250_000_000);
        assert!(settled + 2 < offsets.len());
        assert!(
            gaps(&offsets[settled..])
                .iter()
                .all(|gap| *gap == 500_000_000),
            "series[0] must own draws after the trailing ramp revision: {offsets:?}"
        );
        // Re-run the complete issuer/worker-group simulation, not just a
        // shared timing component, to pin deterministic dispatch ordering.
        for _ in 0..3 {
            assert_eq!(coauthored(), offsets);
        }
    }

    /// A `rate_series` must drive the arrival rate along its authored schedule.
    /// Unlike a ramp it can also *slow down*, which is the property no ramp
    /// test can cover: the series below rises then falls, and the gaps must
    /// follow it in both directions.
    #[test]
    fn a_rate_series_drives_the_arrival_rate_up_and_back_down() {
        let offsets = dispatch_offsets_under_sim(IssuerPhase {
            full_pass: None,
            requests: Some(140),
            // The authored rate is what the pacer's generator starts at; the
            // series overrides it synchronously before the first arrival.
            rate_per_sec: Some(10.0),
            arrival: ArrivalShape {
                pattern: ArrivalPattern::Constant,
                ..ArrivalShape::default()
            },
            rate_series: Some(
                RateSeriesSchedule::new([(0.0, 4.0), (2.0, 40.0), (4.0, 4.0)]).unwrap(),
            ),
            ..IssuerPhase::default()
        });
        let gaps = gaps(&offsets);
        let narrowest = gaps.iter().copied().min().expect("at least two arrivals");
        let last = gaps.last().copied().expect("at least two arrivals");

        // The series' own `t = 0` rate of 4qps, applied synchronously before
        // the pacer draws slot zero -- so the authored `rate_per_sec` of 10qps
        // (a 100ms first interval) never reaches the wire.
        assert_eq!(
            offsets.first().copied(),
            Some(250_000_000),
            "the series' t=0 rate of 4qps must pace the first arrival: {offsets:?}"
        );
        assert_eq!(
            narrowest, 25_000_000,
            "the series' peak of 40qps must be reached exactly: {gaps:?}"
        );
        assert!(
            last >= 5 * narrowest,
            "the series' descent back to 4qps must widen the gaps again: {gaps:?}"
        );
    }

    /// The load-bearing, otherwise-unasserted property behind every jittered
    /// test above: `run_phase` calls `fire_ns` again for the same `issued`
    /// index whenever a credit is handed back (an unplaceable draw, or a
    /// duration deadline crossed mid-pace) rather than consuming a fresh
    /// index. A `fire_ns` that instead drew a new interval on retry would
    /// pass every other test in this module -- none of them exercise a
    /// retry -- while silently skewing every arrival after the retried one
    /// in any real run that hits drain or eviction, which is routine.
    #[test]
    fn fire_ns_is_idempotent_for_a_retried_index() {
        let phase = IssuerPhase {
            full_pass: None,
            rate_per_sec: Some(150.0),
            arrival: ArrivalShape {
                pattern: ArrivalPattern::Gamma,
                smoothness: Some(0.5),
                rng_root: RngRoot::new(Some(4_242)),
            },
            ..IssuerPhase::default()
        };
        let mut pacer = PhasePacer::for_phase(&phase).unwrap();

        let slot_0 = pacer.fire_ns(0, 0).expect("paced");
        assert_eq!(
            pacer.fire_ns(0, 0),
            Some(slot_0),
            "re-asking for the same index before advancing must return the identical fire time, \
             not draw a fresh interval"
        );
        assert_eq!(
            pacer.fire_ns(0, 0),
            Some(slot_0),
            "idempotence must hold across more than one retry of the same index"
        );

        let slot_1 = pacer.fire_ns(0, 1).expect("advances");
        assert_ne!(
            slot_1, slot_0,
            "advancing to the next index must draw a new interval, not repeat the last one"
        );
        assert_eq!(
            pacer.fire_ns(0, 1),
            Some(slot_1),
            "the newly-advanced index must also be idempotent on retry"
        );
    }

    /// A `duration`-bounded phase ends on the controller's own deadline, with
    /// no request budget and nothing on the worker-group side bounding it.
    #[test]
    fn a_duration_bounded_phase_stops_issuing_at_its_deadline() {
        const RATE_PER_SEC: f64 = 500.0;
        const DURATION_NS: i64 = 1_000_000_000;
        let offsets = dispatch_offsets_under_sim(IssuerPhase {
            full_pass: None,
            requests: None,
            duration_ns: Some(DURATION_NS),
            rate_per_sec: Some(RATE_PER_SEC),
            ..IssuerPhase::default()
        });
        // The grid is 2ms, so the phase admits slots 0..500 and stops at the
        // first slot that would fire at or after the deadline.
        assert_eq!(
            offsets.len(),
            499,
            "a 1s phase at 500/s excludes the first arrival at its exact deadline"
        );
        assert!(
            offsets.last().copied().expect("a dispatch") < DURATION_NS,
            "no credit may be issued at or after the deadline"
        );
    }

    #[test]
    fn evicting_an_idle_group_does_not_report_terminal_worker_loss() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(1);
        let (mut issuer, _source, _ends) =
            controller_on(1, CorpusConversationCursor::uniform(1, 1), clock.clone());
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: super::super::protocol::worker_group_worker_id(0),
                    worker_slots: 1,
                    at: aiperf_workloads::routing::ids::Tick(1),
                },
            ))
            .unwrap();
        let policy = LivenessPolicy {
            timeout_ns: 600_000_000_000,
            sweep_interval_ns: 5_000_000_000,
        };
        for second in (5..=615).step_by(5) {
            clock.advance_to(second * 1_000_000_000);
            issuer.sweep_stale_worker_groups(policy).unwrap();
        }
        assert!(!issuer.dispatcher().router().is_registered(0));
        assert!(issuer.outcome.evicted_worker_groups.is_empty());
        assert_eq!(issuer.outcome.idle_evicted_worker_groups, vec![0]);
        assert_eq!(issuer.outcome.terminals.worker_loss, 0);
    }

    /// A group that executed credits and then drained still owes the run its
    /// artifacts, so its silence eviction is terminal, never idle: the
    /// controller refuses idle excusal for a member with lifetime placements,
    /// and an idle classification would leave collection waiting on a
    /// terminal partition that can never ship until `collect_timeout`.
    #[test]
    fn a_drained_group_with_lifetime_placements_is_terminally_evicted() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(1);
        let (mut issuer, _source, _ends) =
            controller_on(1, CorpusConversationCursor::uniform(1, 1), clock.clone());
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: super::super::protocol::worker_group_worker_id(0),
                    worker_slots: 1,
                    at: aiperf_workloads::routing::ids::Tick(1),
                },
            ))
            .unwrap();
        // The group executed and returned credits earlier in the run; nothing
        // is in flight, so the sweep's report is not anomalous.
        issuer.outcome.placements.insert(0, 3);
        let policy = LivenessPolicy {
            timeout_ns: 600_000_000_000,
            sweep_interval_ns: 5_000_000_000,
        };
        for second in (5..=615).step_by(5) {
            clock.advance_to(second * 1_000_000_000);
            issuer.sweep_stale_worker_groups(policy).unwrap();
        }
        assert!(!issuer.dispatcher().router().is_registered(0));
        assert_eq!(issuer.outcome.evicted_worker_groups, vec![0]);
        assert!(issuer.outcome.idle_evicted_worker_groups.is_empty());
    }

    /// A graph frontier cannot receive another acknowledgement from a group the
    /// issuer already evicted. The surviving group's acknowledgement completes
    /// the barrier instead of replacing the eviction with an actuator error.
    #[tokio::test(start_paused = true)]
    async fn a_graph_barrier_completes_after_the_other_group_is_evicted() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(1);
        let (mut issuer, mut source, ends) =
            controller_on(2, CorpusConversationCursor::uniform(6, 1), clock.clone());
        let (notifications, mut notices) = tokio::sync::mpsc::unbounded_channel();
        issuer = issuer
            .with_graph_control()
            .unwrap()
            .with_eviction_notifications(notifications);
        for group in 0..2 {
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    0,
                    WorkerGroupCreditEvent::Connected {
                        worker: super::super::protocol::worker_group_worker_id(group),
                        worker_slots: 1,
                        at: Tick(1),
                    },
                ))
                .unwrap();
        }
        issuer
            .graph_control
            .as_mut()
            .unwrap()
            .begin(0, GraphPhaseMode::WarmupDirective);
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                1,
                WorkerGroupCreditEvent::GraphWarmupCompleted {
                    worker: super::super::protocol::worker_group_worker_id(0),
                    phase: 0,
                    successful: true,
                    at: Tick(1),
                },
            ))
            .unwrap();

        let policy = LivenessPolicy {
            timeout_ns: 150_000_000,
            sweep_interval_ns: 25_000_000,
        };
        for step in 1..=10_i64 {
            let now_ns = 1 + step * 25_000_000;
            clock.advance_to(now_ns);
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    0,
                    (step + 1) as u64,
                    WorkerGroupCreditEvent::Pong {
                        worker: super::super::protocol::worker_group_worker_id(0),
                        ping_at: Tick(0),
                        at: Tick(now_ns as u64),
                    },
                ))
                .unwrap();
            issuer.sweep_stale_worker_groups(policy).unwrap();
        }
        assert!(issuer.dispatcher.router().is_registered(0));
        assert!(!issuer.dispatcher.router().is_registered(1));
        assert_eq!(issuer.outcome.idle_evicted_worker_groups, vec![1]);
        let notice = notices.try_recv().unwrap();
        assert_eq!(notice.worker_group_id, 1);
        assert_eq!(notice.placed, 0);
        assert!(notice.is_idle);
        assert!(notices.try_recv().is_err());
        // A regression must fail as a closed lane rather than hanging behind
        // live channels with no liveness driver installed.
        drop(ends);

        issuer
            .wait_graph_barrier(&mut source, GraphBarrier::Warmup)
            .await
            .expect("the evicted group's missing acknowledgement is excused");

        // A duplicate announcement for the surviving member stays idempotent:
        // its valid acknowledgement is not reset.
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                100,
                WorkerGroupCreditEvent::Connected {
                    worker: super::super::protocol::worker_group_worker_id(0),
                    worker_slots: 1,
                    at: Tick(clock.now_ns() as u64),
                },
            ))
            .unwrap();
        assert!(issuer.graph_control.as_ref().unwrap().completed().unwrap());

        // Graph setup cannot be replayed to a reconnection, so even an idle
        // eviction is terminal for graph routing. The member cannot return
        // without its prerequisite directives and become a permanent barrier.
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                1,
                1,
                WorkerGroupCreditEvent::Connected {
                    worker: super::super::protocol::worker_group_worker_id(1),
                    worker_slots: 1,
                    at: Tick(clock.now_ns() as u64),
                },
            ))
            .unwrap();
        assert!(!issuer.dispatcher.router().is_registered(1));
        assert!(issuer.graph_control.as_ref().unwrap().is_evicted(1));
        issuer
            .wait_graph_barrier(&mut source, GraphBarrier::Warmup)
            .await
            .expect("a refused reconnection cannot reopen the barrier");
    }

    /// Stored readiness from a prior registration never excuses an unexcused
    /// authority loss, even when every graph slot already appears satisfied.
    #[tokio::test(start_paused = true)]
    async fn an_unexcused_deregistration_fails_a_satisfied_graph_barrier() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(1);
        let (mut issuer, mut source, _ends) =
            controller_on(2, CorpusConversationCursor::uniform(6, 1), clock);
        issuer = issuer.with_graph_control().unwrap();
        for group in 0..2 {
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    0,
                    WorkerGroupCreditEvent::Connected {
                        worker: super::super::protocol::worker_group_worker_id(group),
                        worker_slots: 1,
                        at: Tick(1),
                    },
                ))
                .unwrap();
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    1,
                    WorkerGroupCreditEvent::GraphPhaseReady {
                        worker: super::super::protocol::worker_group_worker_id(group),
                        phase: 0,
                        at: Tick(1),
                    },
                ))
                .unwrap();
        }
        issuer
            .dispatcher
            .router_mut()
            .replace_worker_group_incarnation(1)
            .unwrap();
        assert!(!issuer.graph_control.as_ref().unwrap().is_evicted(1));

        let error = issuer
            .wait_graph_barrier(&mut source, GraphBarrier::Ready)
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("graph directive lost a worker group's authority or frontier"),
            "{error}"
        );
    }

    /// Every graph directive family uses the surviving topology after eviction:
    /// prefill targets, phase start, and final-window flush all reach the live
    /// member, and only its acknowledgements are required.
    #[tokio::test(start_paused = true)]
    async fn graph_directives_after_eviction_reach_only_the_survivor() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(1);
        let (mut issuer, mut source, mut ends) =
            controller_on(2, CorpusConversationCursor::uniform(6, 1), clock.clone());
        issuer = issuer.with_graph_control().unwrap();
        for group in 0..2 {
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    0,
                    WorkerGroupCreditEvent::Connected {
                        worker: super::super::protocol::worker_group_worker_id(group),
                        worker_slots: 1,
                        at: Tick(1),
                    },
                ))
                .unwrap();
        }
        issuer
            .dispatcher
            .router_mut()
            .retire_worker_group(1, ShutdownReason::ControllerFailure)
            .unwrap();
        issuer.graph_control.as_mut().unwrap().evict(1).unwrap();
        issuer
            .dispatcher
            .router_mut()
            .fence_worker_group_reconnection(1)
            .unwrap();
        for group in 0..2 {
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    1,
                    WorkerGroupCreditEvent::GraphPhaseReady {
                        worker: super::super::protocol::worker_group_worker_id(group),
                        phase: 1,
                        at: Tick(1),
                    },
                ))
                .unwrap();
        }

        let dir = tempfile::TempDir::new().unwrap();
        let phase = IssuerPhase {
            graph_mode: Some(GraphPhaseMode::TraceCredits),
            graph_artifact_dir: Some(dir.path().to_path_buf()),
            prefill_concurrency: Some(2),
            requests: Some(1),
            ..IssuerPhase::default()
        };
        let begin = issuer.begin_graph_phase(&mut source, 1, &phase);
        let acknowledge = async {
            let frame = WorkerGroupCreditClient::recv(&mut ends[0])
                .await
                .unwrap()
                .unwrap();
            let (generation, limit) = match frame.command {
                ControllerCreditCommand::GraphPrefillTarget {
                    phase: 1,
                    generation,
                    limit,
                } => (generation, limit),
                other => panic!("expected the survivor's prefill target, got {other:?}"),
            };
            ends[0]
                .send(&WorkerGroupCreditEvent::GraphPrefillApplied {
                    worker: super::super::protocol::worker_group_worker_id(0),
                    phase: 1,
                    generation,
                    limit,
                    at: Tick(1),
                })
                .await
                .unwrap();
        };
        let (started, ()) = futures::join!(begin, acknowledge);
        assert!(!started.unwrap());
        assert!(
            dir.path()
                .join("graph_prefill_status-phase-1-generation-1.json")
                .is_file()
        );
        let frame = WorkerGroupCreditClient::recv(&mut ends[0])
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            frame.command,
            ControllerCreditCommand::BeginGraphPhase { phase: 1 }
        ));

        let flush = issuer.flush_graph_window(&mut source, 1);
        let acknowledge = async {
            let frame = WorkerGroupCreditClient::recv(&mut ends[0])
                .await
                .unwrap()
                .unwrap();
            assert!(matches!(
                frame.command,
                ControllerCreditCommand::FlushGraphWindow { phase: 1 }
            ));
            ends[0]
                .send(&WorkerGroupCreditEvent::GraphWindowFlushed {
                    worker: super::super::protocol::worker_group_worker_id(0),
                    phase: 1,
                    at: Tick(1),
                })
                .await
                .unwrap();
        };
        let (result, ()) = futures::join!(flush, acknowledge);
        result.unwrap();
        assert!(issuer.graph_control.as_ref().unwrap().flushed());

        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                3,
                WorkerGroupCreditEvent::GraphPhaseReady {
                    worker: super::super::protocol::worker_group_worker_id(0),
                    phase: 2,
                    at: Tick(1),
                },
            ))
            .unwrap();
        let warmup = IssuerPhase {
            graph_mode: Some(GraphPhaseMode::WarmupDirective),
            graph_artifact_dir: Some(dir.path().to_path_buf()),
            concurrency: Some(4),
            prefill_concurrency: Some(2),
            ..IssuerPhase::default()
        };
        let begin = issuer.begin_graph_phase(&mut source, 2, &warmup);
        let acknowledge = async {
            let frame = WorkerGroupCreditClient::recv(&mut ends[0])
                .await
                .unwrap()
                .unwrap();
            assert!(matches!(
                frame.command,
                ControllerCreditCommand::BeginGraphPhase { phase: 2 }
            ));
            ends[0]
                .send(&WorkerGroupCreditEvent::GraphWarmupCompleted {
                    worker: super::super::protocol::worker_group_worker_id(0),
                    phase: 2,
                    successful: true,
                    at: Tick(1),
                })
                .await
                .unwrap();
        };
        let (started, ()) = futures::join!(begin, acknowledge);
        assert!(started.unwrap());
        let status: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("graph_warmup_directive-phase-2.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(status["effective_configured_session_capacity"], 2);
        assert_eq!(status["effective_configured_node_capacity"], 1);
        assert_eq!(
            status["worker_group_session_caps"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        loop {
            match futures::poll!(WorkerGroupCreditClient::recv(&mut ends[1])) {
                std::task::Poll::Ready(Ok(Some(frame))) => assert!(
                    !matches!(
                        frame.command,
                        ControllerCreditCommand::BeginGraphPhase { .. }
                            | ControllerCreditCommand::FlushGraphWindow { .. }
                            | ControllerCreditCommand::GraphPrefillTarget { .. }
                    ),
                    "the evicted member must not receive later graph directives"
                ),
                std::task::Poll::Ready(Ok(None)) => break,
                std::task::Poll::Ready(Err(error)) => panic!("evicted lane failed: {error}"),
                std::task::Poll::Pending => break,
            }
        }
    }

    /// An eviction landing during the initial prefill wait must shrink the
    /// subsequently constructed phase-start roster, not merely later directives.
    #[tokio::test(start_paused = true)]
    async fn phase_start_uses_surviving_recipient_count() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(1);
        let (mut issuer, mut source, mut ends) =
            controller_on(2, CorpusConversationCursor::uniform(6, 1), clock.clone());
        let liveness = LivenessPolicy {
            timeout_ns: 10,
            sweep_interval_ns: 5,
        };
        issuer = issuer.with_graph_control().unwrap().with_liveness(liveness);
        for group in 0..2 {
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    0,
                    WorkerGroupCreditEvent::Connected {
                        worker: super::super::protocol::worker_group_worker_id(group),
                        worker_slots: 1,
                        at: Tick(1),
                    },
                ))
                .unwrap();
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    1,
                    WorkerGroupCreditEvent::GraphPhaseReady {
                        worker: super::super::protocol::worker_group_worker_id(group),
                        phase: 1,
                        at: Tick(1),
                    },
                ))
                .unwrap();
        }
        // Seed the first suspicion while the survivor refreshes its liveness.
        // The next due sweep, serviced by the pending prefill wait, confirms
        // and evicts group 1 without a wall-clock or task-scheduling race.
        clock.advance_to(100);
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                2,
                WorkerGroupCreditEvent::Dispatchable {
                    worker: super::super::protocol::worker_group_worker_id(0),
                    dispatchable: true,
                    at: Tick(100),
                },
            ))
            .unwrap();
        issuer.sweep_stale_worker_groups(liveness).unwrap();
        assert!(!issuer.graph_control.as_ref().unwrap().is_evicted(1));
        let dir = tempfile::TempDir::new().unwrap();
        let phase = IssuerPhase {
            graph_mode: Some(GraphPhaseMode::TraceCredits),
            graph_artifact_dir: Some(dir.path().to_path_buf()),
            prefill_concurrency: Some(2),
            requests: Some(1),
            ..IssuerPhase::default()
        };
        let begin = issuer.begin_graph_phase(&mut source, 1, &phase);
        let acknowledge = async {
            let frame = WorkerGroupCreditClient::recv(&mut ends[0])
                .await
                .unwrap()
                .unwrap();
            let (generation, limit) = match frame.command {
                ControllerCreditCommand::GraphPrefillTarget {
                    phase: 1,
                    generation,
                    limit,
                } => (generation, limit),
                other => panic!("expected an initial prefill target, got {other:?}"),
            };
            let frame = WorkerGroupCreditClient::recv(&mut ends[1])
                .await
                .unwrap()
                .unwrap();
            assert!(matches!(
                frame.command,
                ControllerCreditCommand::GraphPrefillTarget { phase: 1, .. }
            ));
            clock.advance_to(105);
            ends[0]
                .send(&WorkerGroupCreditEvent::GraphPrefillApplied {
                    worker: super::super::protocol::worker_group_worker_id(0),
                    phase: 1,
                    generation,
                    limit,
                    at: Tick(clock.now_ns() as u64),
                })
                .await
                .unwrap();
        };
        let (started, ()) = futures::join!(begin, acknowledge);
        assert!(!started.unwrap());
        assert!(issuer.graph_control.as_ref().unwrap().is_evicted(1));
        assert!(!issuer.dispatcher.router().is_registered(1));
        let frame = WorkerGroupCreditClient::recv(&mut ends[0])
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            frame.command,
            ControllerCreditCommand::BeginGraphPhase { phase: 1 }
        ));
        loop {
            match futures::poll!(WorkerGroupCreditClient::recv(&mut ends[1])) {
                std::task::Poll::Ready(Ok(Some(frame))) => assert!(
                    matches!(
                        frame.command,
                        ControllerCreditCommand::GraphPrefillTarget { .. }
                    ),
                    "only the pre-eviction target may remain on this lane"
                ),
                std::task::Poll::Ready(Ok(None)) => break,
                std::task::Poll::Ready(Err(error)) => panic!("evicted lane failed: {error}"),
                std::task::Poll::Pending => break,
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_empty_graph_topology_fails_before_any_directive() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (mut issuer, mut source, _ends) =
            controller_on(2, CorpusConversationCursor::uniform(6, 1), clock);
        issuer = issuer.with_graph_control().unwrap();
        let control = issuer.graph_control.as_mut().unwrap();
        control.evict(0).unwrap();
        control.evict(1).unwrap();
        assert!(issuer.graph_directive_recipient_count().is_err());
        assert!(
            issuer
                .wait_graph_barrier(&mut source, GraphBarrier::Warmup)
                .await
                .is_err()
        );
    }

    /// A worker group that stops proving liveness must not strand the run: the
    /// router's one worker-removal path reclaims everything it held, the loss
    /// is visible in the outcome, and the phase still completes on the
    /// survivor.
    #[tokio::test(start_paused = true)]
    async fn a_silent_worker_group_is_evicted_and_the_phase_still_completes() {
        const BUDGET: u64 = 12;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (issuer, mut source, mut ends) =
                    controller(2, CorpusConversationCursor::uniform(32, 1));
                let mut issuer = issuer.with_liveness(LivenessPolicy {
                    timeout_ns: 150_000_000,
                    sweep_interval_ns: 25_000_000,
                });
                let silent = ends.remove(1);
                tokio::task::spawn_local(scripted_worker_group(
                    0,
                    ends.remove(0),
                    Answer::Return(CreditReturnKind::Normal),
                    log.clone(),
                ));
                tokio::task::spawn_local(silent_worker_group(1, silent));
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let outcome = issuer
                    .run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: Some(BUDGET),
                            concurrency: Some(3),
                            ..IssuerPhase::default()
                        }],
                    )
                    .await
                    .expect("the phase completes despite losing a worker group");

                assert_eq!(outcome.issued, BUDGET);
                assert_eq!(
                    outcome.terminals.total(),
                    BUDGET,
                    "every dispatched credit terminated exactly once, across both \
                     terminal paths: {:?}",
                    outcome.terminals
                );
                assert!(
                    outcome.terminals.worker_loss > 0,
                    "the silent group held credits that must have been reclaimed"
                );
                assert!(
                    outcome.evicted_worker_groups.contains(&1),
                    "the silent worker group must be named in the outcome"
                );
                assert!(
                    !issuer.dispatcher().router().is_registered(1),
                    "an evicted group must not be routable again"
                );
                assert_eq!(issuer.in_flight(), 0);
            })
            .await;
    }

    /// The sweep is periodic, not idle-gated. A surviving group keeps
    /// the inbound lane busy with an unsolicited `Pong` every 10 ms -- tighter
    /// than the 25 ms sweep interval, so an idle-gated sweep (a fresh
    /// `sleep(sweep_interval_ns)` rebuilt per serviced event inside a `biased`
    /// select) could never fire and this run could never complete. With the
    /// sweep anchored on an absolute injected-clock deadline, the silent group
    /// is evicted on cadence even so:
    ///
    /// - the liveness clocks are re-based when registration completes
    ///   (virtual t=0), and the first serviced wait installs the sweep schedule
    ///   one interval out;
    /// - sweeps fire at 25, 50, ..., 150 ms with the silent group not yet past
    ///   the 150 ms cutoff (`now - baseline > timeout`, strictly);
    /// - 175 ms: the group is stale and collects its first strike (suspected);
    /// - 200 ms: still stale, second strike -- evicted, its held credit
    ///   reclaimed as `WorkerLoss`, and the phase drains immediately after.
    ///
    /// Everything runs on a `SimClock`, so the bound is exact and cannot flake
    /// under load: the run must complete at the 200 ms sweep, inside
    /// `(timeout, timeout + 2 * interval + one driver step]`.
    #[tokio::test(start_paused = true)]
    async fn a_busy_credit_lane_cannot_starve_the_liveness_sweep() {
        const TIMEOUT_NS: u64 = 150_000_000;
        const SWEEP_INTERVAL_NS: i64 = 25_000_000;
        const HEARTBEAT_NS: i64 = 10_000_000;
        const BUDGET: u64 = 12;
        const DRIVER_STEP_NS: i64 = 5_000_000;
        /// One second of virtual time is far past the expected 200 ms
        /// completion; reaching it means the sweep starved.
        const DRIVER_STEPS: i64 = 200;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let pongs = Rc::new(Cell::new(0_u64));
                let (issuer, mut source, mut ends) =
                    controller_on(2, CorpusConversationCursor::uniform(32, 1), clock.clone());
                let mut issuer = issuer.with_liveness(LivenessPolicy {
                    timeout_ns: TIMEOUT_NS,
                    sweep_interval_ns: SWEEP_INTERVAL_NS,
                });
                let silent = ends.remove(1);
                tokio::task::spawn_local(busy_worker_group(
                    0,
                    ends.remove(0),
                    clock.clone(),
                    HEARTBEAT_NS,
                    log.clone(),
                    pongs.clone(),
                ));
                tokio::task::spawn_local(silent_worker_group(1, silent));
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let finished: RunCompletion = Rc::new(RefCell::new(None));
                let finished_writer = finished.clone();
                tokio::task::spawn_local(async move {
                    let result = issuer
                        .run(
                            &mut source,
                            &[IssuerPhase {
                                full_pass: None,
                                requests: Some(BUDGET),
                                concurrency: Some(2),
                                ..IssuerPhase::default()
                            }],
                        )
                        .await;
                    *finished_writer.borrow_mut() = Some((result, issuer));
                });

                let mut completed_at_ns = None;
                for step in 1..=DRIVER_STEPS {
                    clock.advance_to(step * DRIVER_STEP_NS);
                    settle().await;
                    if finished.borrow().is_some() {
                        completed_at_ns = Some(step * DRIVER_STEP_NS);
                        break;
                    }
                }
                let completed_at_ns = completed_at_ns.unwrap_or_else(|| {
                    panic!(
                        "the phase must complete under a busy lane: an idle-gated sweep would \
                         starve behind the {HEARTBEAT_NS} ns Pong stream and never evict"
                    )
                });
                let (result, issuer) = finished
                    .borrow_mut()
                    .take()
                    .expect("the completed run's outcome");
                let outcome = result.expect("the phase completes despite losing a worker group");

                assert!(
                    completed_at_ns > TIMEOUT_NS as i64
                        && completed_at_ns
                            <= TIMEOUT_NS as i64 + 2 * SWEEP_INTERVAL_NS + DRIVER_STEP_NS,
                    "eviction is bounded by the liveness timeout, not the budget drain: \
                     completed at {completed_at_ns} ns, expected the 200 ms sweep \
                     (timeout {TIMEOUT_NS} + two-strike confirmation at 2 x {SWEEP_INTERVAL_NS})"
                );
                assert_eq!(outcome.issued, BUDGET);
                assert_eq!(
                    outcome.terminals.normal,
                    BUDGET - 1,
                    "every surviving-group credit completed normally: {:?}",
                    outcome.terminals
                );
                assert_eq!(
                    outcome.terminals.worker_loss, 1,
                    "the silent group's one held credit was reclaimed: {:?}",
                    outcome.terminals
                );
                assert_eq!(outcome.terminals.total(), BUDGET);
                assert_eq!(
                    outcome.evicted_worker_groups,
                    vec![1],
                    "the silent group is the named eviction"
                );
                assert!(
                    issuer.dispatcher().router().is_registered(0),
                    "the busy group proves liveness through the whole run and is never swept"
                );
                assert!(
                    !issuer.dispatcher().router().is_registered(1),
                    "an evicted group must not be routable again"
                );
                assert_eq!(issuer.in_flight(), 0);
                assert!(
                    pongs.get() >= 10,
                    "the lane was busy through the eviction window -- {} Pongs serviced, \
                     one every {HEARTBEAT_NS} ns against a {SWEEP_INTERVAL_NS} ns sweep interval",
                    pongs.get()
                );
            })
            .await;
    }

    /// The worker-restart shape: the first incarnation connects and holds
    /// every credit it is handed (a killed pod never answers), then — once the
    /// test publishes its replacement, exactly as admission does when the
    /// JobSet successor re-admits — the successor re-announces the SAME
    /// routing identity, heartbeats like any live group, and answers normally
    /// from there.
    async fn reincarnating_worker_group(
        worker_group_id: u32,
        mut lane: LoopbackWorkerGroupCredits,
        clock: Rc<dyn Clock>,
        heartbeat_ns: i64,
        restart: Rc<tokio::sync::Notify>,
        log: DispatchLog,
    ) {
        if lane
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(worker_group_id),
                worker_slots: 2,
                at: Tick(0),
            })
            .await
            .is_err()
        {
            return;
        }
        let mut sequence = 1_u64;
        let mut restarted = false;
        loop {
            let beat = clock.clone().sleep(heartbeat_ns);
            tokio::select! {
                biased;
                frame = WorkerGroupCreditClient::recv(&mut lane) => {
                    match frame {
                        Ok(Some(frame)) => match &frame.command {
                            ControllerCreditCommand::Credit(dispatch) => {
                                log.borrow_mut()
                                    .push((worker_group_id, dispatch.as_ref().clone()));
                                if !restarted {
                                    // The doomed incarnation never answers.
                                    continue;
                                }
                                let event = WorkerGroupCreditFrame::new(
                                    worker_group_id,
                                    sequence,
                                    WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                        worker: worker_group_worker_id(worker_group_id),
                                        credit: dispatch.credit,
                                        kind: CreditReturnKind::Normal,
                                        at: Tick(0),
                                        context_overflow: false,
                                        completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                                        end_conversation_on_truncation: false,
                                    }),
                                );
                                sequence += 1;
                                if lane.send(&event.event).await.is_err() {
                                    return;
                                }
                            }
                            ControllerCreditCommand::Shutdown { .. } => return,
                            _ => {}
                        },
                        // The lane is gone; the run is over.
                        _ => return,
                    }
                }
                () = restart.notified(), if !restarted => {
                    restarted = true;
                    // The successor's credit-lane announcement: the same
                    // routing identity and the same admitted width.
                    if lane
                        .send(&WorkerGroupCreditEvent::Connected {
                            worker: worker_group_worker_id(worker_group_id),
                            worker_slots: 2,
                            at: Tick(0),
                        })
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                () = beat, if restarted => {
                    // The live successor heartbeats unconditionally — exactly
                    // what keeps the liveness sweep from ever evicting the
                    // group, so without the replacement settle the held
                    // credits would pin the phase forever.
                    let pong = WorkerGroupCreditFrame::new(
                        worker_group_id,
                        sequence,
                        WorkerGroupCreditEvent::Pong {
                            worker: worker_group_worker_id(worker_group_id),
                            ping_at: Tick(0),
                            at: Tick(0),
                        },
                    );
                    sequence += 1;
                    if lane.send(&pong.event).await.is_err() {
                        return;
                    }
                }
            }
        }
    }

    /// The Kubernetes chaos shape, end to end at the issuer: a worker group is
    /// killed holding credits, its JobSet successor re-admits (admission
    /// fences the predecessor and publishes the replacement) and re-announces
    /// the same routing identity. The fenced incarnation's held credits must
    /// settle as `WorkerLoss` AT THE REPLACEMENT — not after the liveness
    /// timeout, which the live successor's heartbeats would otherwise defer
    /// forever — and the run completes on the successor with the group still
    /// registered and unevicted.
    ///
    /// The 600 s liveness timeout against a 1 s driver bound is the proof
    /// that nothing here is settled by silence: only the published
    /// replacement can end this phase.
    #[tokio::test(start_paused = true)]
    async fn a_replaced_incarnation_fails_held_credits_and_the_run_completes_on_the_successor() {
        const BUDGET: u64 = 4;
        const HEARTBEAT_NS: i64 = 10_000_000;
        const LIVENESS_TIMEOUT_NS: u64 = 600_000_000_000;
        const SWEEP_INTERVAL_NS: i64 = 25_000_000;
        const DRIVER_STEP_NS: i64 = 5_000_000;
        /// One second of virtual time is 600x inside the liveness timeout:
        /// reaching it uncompleted means the replacement did not settle
        /// anything and the phase hung exactly like the chaos run.
        const DRIVER_STEPS: i64 = 200;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (issuer, mut source, mut ends) =
                    controller_on(1, CorpusConversationCursor::uniform(8, 1), clock.clone());
                let replaced = crate::distributed::run_admission::ReplacedIncarnations::default();
                let mut issuer = issuer
                    .with_liveness(LivenessPolicy {
                        timeout_ns: LIVENESS_TIMEOUT_NS,
                        sweep_interval_ns: SWEEP_INTERVAL_NS,
                    })
                    .with_replaced_incarnations(replaced.clone());
                let restart = Rc::new(tokio::sync::Notify::new());
                tokio::task::spawn_local(reincarnating_worker_group(
                    0,
                    ends.remove(0),
                    clock.clone(),
                    HEARTBEAT_NS,
                    restart.clone(),
                    log.clone(),
                ));
                issuer
                    .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let finished: RunCompletion = Rc::new(RefCell::new(None));
                let finished_writer = finished.clone();
                tokio::task::spawn_local(async move {
                    let result = issuer
                        .run(
                            &mut source,
                            &[IssuerPhase {
                                full_pass: None,
                                requests: Some(BUDGET),
                                concurrency: Some(2),
                                ..IssuerPhase::default()
                            }],
                        )
                        .await;
                    *finished_writer.borrow_mut() = Some((result, issuer));
                });

                // The first incarnation receives and holds two credits (the
                // concurrency cap): the chaos kill lands here.
                settle().await;
                assert_eq!(
                    log.borrow().len(),
                    2,
                    "the phase filled its concurrency cap on the first incarnation"
                );

                // The kill and the JobSet recreation: admission fences the
                // predecessor and publishes the replacement; the successor
                // then re-announces on the credit lane.
                replaced.publish(0);
                restart.notify_one();

                let mut completed_at_ns = None;
                for step in 1..=DRIVER_STEPS {
                    clock.advance_to(step * DRIVER_STEP_NS);
                    settle().await;
                    if finished.borrow().is_some() {
                        completed_at_ns = Some(step * DRIVER_STEP_NS);
                        break;
                    }
                }
                assert!(
                    completed_at_ns.is_some(),
                    "the phase must complete on the published replacement: the live \
                     successor's heartbeats keep the liveness sweep from ever firing, \
                     so without the replacement settle this hangs exactly like the \
                     chaos run's permanent `profiling` phase"
                );
                let (result, issuer) = finished
                    .borrow_mut()
                    .take()
                    .expect("the completed run's outcome");
                let outcome = result.expect("the phase completes across the pod replacement");
                assert_eq!(outcome.issued, BUDGET);
                assert_eq!(
                    outcome.terminals.worker_loss, 2,
                    "the fenced incarnation's held credits failed fast: {:?}",
                    outcome.terminals
                );
                assert_eq!(
                    outcome.terminals.normal,
                    BUDGET - 2,
                    "the successor served the remaining budget: {:?}",
                    outcome.terminals
                );
                assert_eq!(outcome.terminals.total(), BUDGET);
                assert!(
                    outcome.evicted_worker_groups.is_empty()
                        && outcome.idle_evicted_worker_groups.is_empty(),
                    "a replaced group is not an eviction: its successor still owes the \
                     collection barrier its partition"
                );
                assert!(
                    issuer.dispatcher().router().is_registered(0),
                    "the successor rejoined the same routing identity"
                );
                assert_eq!(issuer.in_flight(), 0);
            })
            .await;
    }

    /// The multi-phase chaos shape: the kill lands AFTER phase 0's boundary
    /// fired, so the re-admitted successor's own phase pipeline starts at 0
    /// while the issuer is on phase 1. The credit lane never replays a fired
    /// boundary on its own, so without the catch-up replay the successor's
    /// phase-0 workload faults on the phase-1 boundary ("phase boundary ahead
    /// of this workload's own phase") and exits without a terminal partition,
    /// stranding the controller's collection barrier until the whole-run
    /// collect deadline — the stuck-profiling failure signature. The replay
    /// must reach the successor before any further credit.
    #[tokio::test(start_paused = true)]
    async fn a_rejoining_successor_receives_the_missed_phase_boundaries_in_order() {
        const HEARTBEAT_NS: i64 = 10_000_000;
        const LIVENESS_TIMEOUT_NS: u64 = 600_000_000_000;
        const SWEEP_INTERVAL_NS: i64 = 25_000_000;
        const DRIVER_STEP_NS: i64 = 5_000_000;
        const DRIVER_STEPS: i64 = 200;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let (issuer, mut source, mut ends) =
                    controller_on(1, CorpusConversationCursor::uniform(8, 1), clock.clone());
                let replaced = crate::distributed::run_admission::ReplacedIncarnations::default();
                let mut issuer = issuer
                    .with_liveness(LivenessPolicy {
                        timeout_ns: LIVENESS_TIMEOUT_NS,
                        sweep_interval_ns: SWEEP_INTERVAL_NS,
                    })
                    .with_replaced_incarnations(replaced.clone());
                let restart = Rc::new(tokio::sync::Notify::new());
                // Every command the lane delivers, in order: credits by id and
                // phase boundaries by phase.
                let commands: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
                tokio::task::spawn_local(phase_tracking_reincarnating_worker_group(
                    0,
                    ends.remove(0),
                    clock.clone(),
                    HEARTBEAT_NS,
                    restart.clone(),
                    commands.clone(),
                ));
                issuer
                    .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                let finished: RunCompletion = Rc::new(RefCell::new(None));
                let finished_writer = finished.clone();
                tokio::task::spawn_local(async move {
                    let result = issuer
                        .run(
                            &mut source,
                            &[
                                IssuerPhase {
                                    full_pass: None,
                                    requests: Some(2),
                                    concurrency: Some(2),
                                    ..IssuerPhase::default()
                                },
                                IssuerPhase {
                                    full_pass: None,
                                    requests: Some(4),
                                    concurrency: Some(2),
                                    ..IssuerPhase::default()
                                },
                            ],
                        )
                        .await;
                    *finished_writer.borrow_mut() = Some((result, issuer));
                });

                // Phase 0 drains on the first incarnation (its two credits
                // answer immediately); the kill lands on the first phase-1
                // credit (the stub's third), which the doomed incarnation
                // never answers.
                let mut killed = false;
                for step in 1..=DRIVER_STEPS {
                    clock.advance_to(step * DRIVER_STEP_NS);
                    settle().await;
                    {
                        let seen = commands.borrow();
                        if !killed && seen.iter().any(|c| c == "credit:3") {
                            killed = true;
                            replaced.publish(0);
                            restart.notify_one();
                        }
                    }
                    if finished.borrow().is_some() {
                        break;
                    }
                }
                assert!(killed, "the driver reached the phase-1 kill point");
                let (result, issuer) = finished
                    .borrow_mut()
                    .take()
                    .expect("the two-phase run completes across the mid-phase replacement");
                let outcome = result.expect("the run completes on the successor");

                let seen = commands.borrow();
                let restart_at = seen
                    .iter()
                    .position(|c| c == "restart")
                    .expect("the successor re-announced");
                let replay_at = seen
                    .iter()
                    .rposition(|c| c == "phase:0")
                    .expect("the successor received the missed phase-0 boundary");
                let final_boundary_at = seen
                    .iter()
                    .rposition(|c| c == "phase:1")
                    .expect("the phase-1 boundary closed the run");
                assert!(
                    restart_at < replay_at && replay_at < final_boundary_at,
                    "the replay lands between the re-announcement and the next live \
                     boundary, so the successor's pipeline walks phases in order and \
                     never faults phase-ahead: {seen:?}"
                );
                assert!(
                    seen[restart_at + 1..replay_at]
                        .iter()
                        .all(|c| !c.starts_with("credit:")),
                    "no credit reaches the successor before its missed boundaries: \
                     the issue loop drains the replay first: {seen:?}"
                );
                assert_eq!(
                    seen[restart_at..]
                        .iter()
                        .filter(|c| *c == "phase:0")
                        .count(),
                    1,
                    "exactly one replayed phase-0 boundary after the rejoin (the first \
                     incarnation already took the live broadcast): {seen:?}"
                );
                assert_eq!(
                    seen.last().map(|entry| entry.as_str()),
                    Some("phase:1"),
                    "the run's final boundary closes phase 1: {seen:?}"
                );
                assert_eq!(outcome.issued, 6);
                assert_eq!(
                    outcome.terminals.worker_loss, 2,
                    "the doomed incarnation's two held phase-1 credits failed fast: {:?}",
                    outcome.terminals
                );
                assert_eq!(outcome.terminals.total(), 6);
                assert!(
                    issuer.dispatcher().router().is_registered(0),
                    "the successor rejoined the same routing identity"
                );
            })
            .await;
    }

    /// Worker stub for the multi-phase replacement test: answers credits on
    /// both incarnations until the kill, records every delivered command in
    /// order, and re-announces the same routing identity on restart.
    async fn phase_tracking_reincarnating_worker_group(
        worker_group_id: u32,
        mut lane: LoopbackWorkerGroupCredits,
        clock: Rc<dyn Clock>,
        heartbeat_ns: i64,
        restart: Rc<tokio::sync::Notify>,
        commands: Rc<RefCell<Vec<String>>>,
    ) {
        if lane
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(worker_group_id),
                worker_slots: 2,
                at: Tick(0),
            })
            .await
            .is_err()
        {
            return;
        }
        let mut sequence = 1_u64;
        let mut restarted = false;
        let mut credits_seen = 0_u64;
        loop {
            let beat = clock.clone().sleep(heartbeat_ns);
            tokio::select! {
                biased;
                frame = WorkerGroupCreditClient::recv(&mut lane) => {
                    match frame {
                        Ok(Some(frame)) => match &frame.command {
                            ControllerCreditCommand::Credit(dispatch) => {
                                credits_seen += 1;
                                commands
                                    .borrow_mut()
                                    .push(format!("credit:{credits_seen}"));
                                // The doomed incarnation answers phase 0 (so
                                // its boundary fires) but holds the first
                                // phase-1 credit; the successor answers
                                // everything it is handed.
                                if restarted || credits_seen <= 2 {
                                    let event = WorkerGroupCreditFrame::new(
                                        worker_group_id,
                                        sequence,
                                        WorkerGroupCreditEvent::Return(CreditReturnEvent {
                                            worker: worker_group_worker_id(worker_group_id),
                                            credit: dispatch.credit,
                                            kind: CreditReturnKind::Normal,
                                            at: Tick(0),
                                            context_overflow: false,
                                            completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                                            end_conversation_on_truncation: false,
                                        }),
                                    );
                                    sequence += 1;
                                    if lane.send(&event.event).await.is_err() {
                                        return;
                                    }
                                }
                            }
                            ControllerCreditCommand::PhaseComplete { phase } => {
                                commands.borrow_mut().push(format!("phase:{phase}"));
                            }
                            ControllerCreditCommand::Shutdown { .. } => return,
                            _ => {}
                        },
                        _ => return,
                    }
                }
                () = restart.notified(), if !restarted => {
                    restarted = true;
                    commands.borrow_mut().push("restart".to_string());
                    if lane
                        .send(&WorkerGroupCreditEvent::Connected {
                            worker: worker_group_worker_id(worker_group_id),
                            worker_slots: 2,
                            at: Tick(0),
                        })
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                () = beat, if restarted => {
                    let pong = WorkerGroupCreditFrame::new(
                        worker_group_id,
                        sequence,
                        WorkerGroupCreditEvent::Pong {
                            worker: worker_group_worker_id(worker_group_id),
                            ping_at: Tick(0),
                            at: Tick(0),
                        },
                    );
                    sequence += 1;
                    if lane.send(&pong.event).await.is_err() {
                        return;
                    }
                }
            }
        }
    }

    #[test]
    fn due_sweep_reconciles_replacement_before_an_empty_ingress_confirmation() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(1);
        let (issuer, mut source, _ends) =
            controller_on(1, CorpusConversationCursor::uniform(4, 1), clock.clone());
        let replaced = crate::distributed::run_admission::ReplacedIncarnations::default();
        let (notifications, mut notices) = tokio::sync::mpsc::unbounded_channel();
        let policy = LivenessPolicy {
            timeout_ns: 10,
            sweep_interval_ns: 5,
        };
        let mut issuer = issuer
            .with_liveness(policy)
            .with_replaced_incarnations(replaced.clone())
            .with_eviction_notifications(notifications);
        issuer.apply_event(&connected(0, 1)).unwrap();
        // This predecessor previously contributed measurements. A confirming
        // silence loss would publish an absorbing exclusion, unlike replacement.
        issuer.outcome.placements.insert(0, 1);
        assert!(!issuer.sweep_if_due(&mut source, policy).unwrap());
        clock.advance_to(16);
        assert!(issuer.sweep_if_due(&mut source, policy).unwrap());
        assert!(issuer.dispatcher.router().is_registered(0));

        replaced.publish(0);
        clock.advance_to(21);
        // No successor frame (or any frame) is queued to trigger apply_event's
        // normal replacement prelude. The common sweep must still apply it.
        assert!(issuer.sweep_if_due(&mut source, policy).unwrap());
        assert!(!issuer.dispatcher.router().is_registered(0));
        assert_eq!(issuer.replaced_awaiting_successor.get(&0), Some(&21));
        assert!(issuer.outcome.evicted_worker_groups.is_empty());
        assert!(issuer.outcome.idle_evicted_worker_groups.is_empty());
        assert!(notices.try_recv().is_err());
        assert!(issuer.has_routable_worker_group());

        issuer.apply_event(&connected(0, 1)).unwrap();
        assert!(issuer.dispatcher.router().is_registered(0));
        assert!(issuer.replaced_awaiting_successor.is_empty());
        assert!(notices.try_recv().is_err());
    }

    /// The crash-loop counterpart of the replacement test: admission publishes
    /// the replacement but the successor dies before its credit-lane
    /// announcement. The drain deregisters the group, which makes it
    /// invisible to the router's liveness sweep — so it must be excused from
    /// the collection barriers at shutdown, not left for the whole-run
    /// collect deadline, and must NOT be excused while the run is still live
    /// (the successor may yet announce).
    #[tokio::test(start_paused = true)]
    async fn a_replacement_whose_successor_never_announces_is_excused_at_shutdown() {
        let (issuer, mut source, _ends) = controller(1, CorpusConversationCursor::uniform(4, 1));
        let replaced = crate::distributed::run_admission::ReplacedIncarnations::default();
        let mut issuer = issuer.with_replaced_incarnations(replaced.clone());
        issuer.apply_event(&connected(0, 2)).unwrap();
        assert!(issuer.dispatcher().router().is_registered(0));

        replaced.publish(0);
        issuer.settle_replaced_incarnations().unwrap();
        assert!(
            !issuer.dispatcher().router().is_registered(0),
            "the fenced identity is deregistered until the successor announces"
        );
        assert!(
            issuer.outcome().evicted_worker_groups.is_empty()
                && issuer.outcome().idle_evicted_worker_groups.is_empty(),
            "nothing is excused while the run is live: the successor may still announce"
        );

        let outcome = issuer
            .shutdown(&mut source, ShutdownReason::RunComplete)
            .await;
        assert_eq!(
            outcome.idle_evicted_worker_groups,
            vec![0],
            "a never-announced successor is excused at shutdown (idle: it never executed)"
        );
        assert!(outcome.evicted_worker_groups.is_empty());
    }

    /// The contrast case: a successor that DID re-announce is an ordinary
    /// registered group again — retired at shutdown, never excused.
    #[tokio::test(start_paused = true)]
    async fn a_reannounced_successor_is_not_excused_at_shutdown() {
        let (issuer, mut source, _ends) = controller(1, CorpusConversationCursor::uniform(4, 1));
        let replaced = crate::distributed::run_admission::ReplacedIncarnations::default();
        let mut issuer = issuer.with_replaced_incarnations(replaced.clone());
        issuer.apply_event(&connected(0, 2)).unwrap();

        replaced.publish(0);
        issuer.settle_replaced_incarnations().unwrap();
        assert!(!issuer.dispatcher().router().is_registered(0));
        // The successor announces the same identity with the same admitted width.
        issuer.apply_event(&connected(0, 2)).unwrap();
        assert!(issuer.dispatcher().router().is_registered(0));

        let outcome = issuer
            .shutdown(&mut source, ShutdownReason::RunComplete)
            .await;
        assert!(
            outcome.evicted_worker_groups.is_empty()
                && outcome.idle_evicted_worker_groups.is_empty(),
            "a successor that announced owes its partition; it is retired, not excused"
        );
    }

    /// The window the chaos-shape test above cannot reproduce: the replacement
    /// drain deregisters the group, and the phase loop routes again BEFORE the
    /// successor's announcement arrives. The default single-worker-group CR
    /// shape is exactly the topology where the replaced group is the last
    /// registered one, so a drain that left the phase loop reading
    /// `registered_worker_groups() == 0` fails the whole run with
    /// `NoWorkerGroups` on a window as wide as one sweep interval — 5 s in
    /// production, where the chaos test's 25 ms sweep and same-tick successor
    /// notification hide it entirely.
    #[tokio::test(start_paused = true)]
    async fn a_drain_does_not_fail_the_run_before_the_successor_announces() {
        const BUDGET: u64 = 4;
        const HEARTBEAT_NS: i64 = 10_000_000;
        const LIVENESS_TIMEOUT_NS: u64 = 600_000_000_000;
        const SWEEP_INTERVAL_NS: i64 = 25_000_000;
        const STEP_NS: i64 = 5_000_000;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (issuer, mut source, mut ends) =
                    controller_on(1, CorpusConversationCursor::uniform(8, 1), clock.clone());
                let replaced = crate::distributed::run_admission::ReplacedIncarnations::default();
                let mut issuer = issuer
                    .with_liveness(LivenessPolicy {
                        timeout_ns: LIVENESS_TIMEOUT_NS,
                        sweep_interval_ns: SWEEP_INTERVAL_NS,
                    })
                    .with_replaced_incarnations(replaced.clone());
                let restart = Rc::new(tokio::sync::Notify::new());
                tokio::task::spawn_local(reincarnating_worker_group(
                    0,
                    ends.remove(0),
                    clock.clone(),
                    HEARTBEAT_NS,
                    restart.clone(),
                    log.clone(),
                ));
                issuer
                    .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");

                // Admission fences the predecessor and publishes the
                // replacement. The drain deregisters the routing identity
                // immediately, and the successor has NOT announced yet: this is
                // the empty topology the phase loop must not read as a dead run.
                replaced.publish(0);
                issuer
                    .settle_replaced_incarnations()
                    .expect("the replacement drains");
                assert_eq!(
                    issuer.dispatcher().router().registered_worker_groups(),
                    0,
                    "the drain leaves no registered group until the successor announces"
                );

                let finished: RunCompletion = Rc::new(RefCell::new(None));
                let finished_writer = finished.clone();
                tokio::task::spawn_local(async move {
                    let result = issuer
                        .run(
                            &mut source,
                            &[IssuerPhase {
                                full_pass: None,
                                requests: Some(BUDGET),
                                concurrency: Some(2),
                                ..IssuerPhase::default()
                            }],
                        )
                        .await;
                    *finished_writer.borrow_mut() = Some((result, issuer));
                });

                // The phase routes against the empty topology and parks waiting
                // for the successor, for several sweep intervals. Without the
                // drain-aware check it fails the run here instead.
                for step in 1..=40 {
                    clock.advance_to(step * STEP_NS);
                    settle().await;
                }
                assert!(
                    finished.borrow().is_none(),
                    "the phase must wait out the replacement window rather than fail the \
                     run; it ended with {:?}",
                    finished
                        .borrow()
                        .as_ref()
                        .map(|(result, _)| result.as_ref().err().map(ToString::to_string))
                );

                // The successor's credit-lane announcement: the same routing
                // identity, and the run completes on it.
                restart.notify_one();
                let mut completed = false;
                for step in 41..=400 {
                    clock.advance_to(step * STEP_NS);
                    settle().await;
                    if finished.borrow().is_some() {
                        completed = true;
                        break;
                    }
                }
                assert!(
                    completed,
                    "the run completes once the successor announces the same identity"
                );
                let (result, issuer) = finished.borrow_mut().take().expect("the outcome");
                let outcome = result.expect("the phase completes across the replacement");
                assert_eq!(outcome.issued, BUDGET);
                assert_eq!(
                    outcome.terminals.normal, BUDGET,
                    "the successor served the whole budget: {:?}",
                    outcome.terminals
                );
                assert_eq!(
                    outcome.terminals.worker_loss, 0,
                    "nothing was in flight when the drain ran: {:?}",
                    outcome.terminals
                );
                assert!(
                    issuer.dispatcher().router().is_registered(0),
                    "the successor rejoined the same routing identity"
                );
                assert_eq!(issuer.in_flight(), 0);
            })
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn issuing_before_every_worker_group_registers_fails_closed() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, mut ends) =
                    controller(3, CorpusConversationCursor::uniform(8, 1));
                // Only one of the three worker groups ever comes up.
                tokio::task::spawn_local(scripted_worker_group(
                    0,
                    ends.remove(0),
                    Answer::Return(CreditReturnKind::Normal),
                    log,
                ));
                let error = issuer
                    .await_worker_groups(&mut source, 3, 100_000_000)
                    .await
                    .expect_err("a partial topology must not start issuing");
                assert!(
                    matches!(
                        error,
                        CreditIssuerError::RegistrationIncomplete {
                            registered: 1,
                            expected: 3,
                            ..
                        }
                    ),
                    "unexpected error: {error}"
                );
            })
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_retires_every_registered_worker_group() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends) =
                    controller(2, CorpusConversationCursor::uniform(8, 1));
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Return(CreditReturnKind::Normal),
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 2, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("registers");
                issuer
                    .run(
                        &mut source,
                        &[IssuerPhase {
                            full_pass: None,
                            requests: Some(6),
                            concurrency: Some(2),
                            ..IssuerPhase::default()
                        }],
                    )
                    .await
                    .expect("the phase completes");

                let outcome = issuer
                    .shutdown(&mut source, ShutdownReason::RunComplete)
                    .await;
                assert_eq!(outcome.terminals.total(), 6, "no phantom terminals");
                for group in 0..2 {
                    assert!(!issuer.dispatcher().router().is_registered(group));
                }
            })
            .await;
    }

    #[test]
    fn every_draw_gets_its_own_session_identity_even_when_the_corpus_wraps() {
        let mut cursor = CorpusConversationCursor::uniform(2, 1);
        let drawn: Vec<PlannedCredit> = (0..5)
            .map(|_| cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap())
            .collect();
        assert_eq!(
            drawn
                .iter()
                .map(|credit| credit.conversation_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 0, 1, 0],
            "the corpus walk wraps"
        );
        let identities: std::collections::BTreeSet<String> = drawn
            .iter()
            .map(|credit| credit.x_correlation_id.to_string())
            .collect();
        assert_eq!(
            identities.len(),
            5,
            "two draws of one conversation must not collide on one sticky binding"
        );
        assert!(drawn.iter().all(|credit| credit.is_final_turn));
    }

    /// The gap this cursor exists to close: a corpus whose conversations have
    /// *different* lengths must mark each one's final turn from its own count,
    /// not from a run-wide assumption. A one-turn conversation must be final at
    /// turn 0 (so the router evicts its sticky binding immediately) while a
    /// four-turn conversation next to it must not be.
    #[test]
    fn each_conversation_runs_its_own_authored_turn_count() {
        // Conversation 0 is single-turn, 1 has two turns, 2 has four.
        let mut cursor = CorpusConversationCursor::with_turn_counts(vec![1, 2, 4]);

        let single = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("conversation 0");
        assert_eq!(single.conversation_index, 0);
        assert!(
            single.is_final_turn,
            "a one-turn conversation is final on turn 0 or its sticky binding is never evicted"
        );
        cursor.on_settled(&single, CreditReturnKind::Normal);

        let two = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("conversation 1");
        assert_eq!(two.conversation_index, 1);
        assert!(!two.is_final_turn, "a two-turn conversation has a turn 1");
        cursor.on_settled(&two, CreditReturnKind::Normal);

        // The continuation the settlement released comes before any new draw.
        let two_final = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("conversation 1 turn 1");
        assert_eq!(two_final.x_correlation_id, two.x_correlation_id);
        assert_eq!(two_final.turn_index, 1);
        assert!(two_final.is_final_turn);
        cursor.on_settled(&two_final, CreditReturnKind::Normal);
        assert_eq!(
            cursor
                .next_credit(CursorAdmission::ANY)
                .unwrap()
                .expect("a new draw")
                .conversation_index,
            2,
            "a settled final turn must release nothing and let the walk advance"
        );
    }

    /// A continuation released after a phase's stop bound belongs to that
    /// phase's worker state, so the next phase starts from a fresh root.
    #[test]
    fn a_new_phase_discards_the_previous_phases_released_continuations() {
        let mut cursor = CorpusConversationCursor::with_turn_counts(vec![2, 1]);
        let first = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("conversation 0 turn 0");
        cursor.on_settled(&first, CreditReturnKind::Failed);
        assert_eq!(
            cursor.discard_released_continuations(),
            vec![first.x_correlation_id.clone()]
        );
        let next = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("a fresh root");
        assert_ne!(next.x_correlation_id, first.x_correlation_id);
        assert_eq!(next.turn_index, 0);
    }

    /// A non-normal terminal releases the conversation's next turn.
    ///
    /// The oracle's `RequestRateStrategy.handle_credit_return` accepts and
    /// ignores the worker's error, so a failed or cancelled turn is one more
    /// sent request whose conversation continues.
    #[test]
    fn a_non_normal_terminal_releases_the_conversations_next_turn() {
        for kind in [CreditReturnKind::Failed, CreditReturnKind::Cancelled] {
            let mut cursor = CorpusConversationCursor::with_turn_counts(vec![2]);
            let first = cursor
                .next_credit(CursorAdmission::ANY)
                .unwrap()
                .expect("conversation 0 turn 0");
            assert!(!first.is_final_turn);
            cursor.on_settled(&first, kind);
            let second = cursor
                .next_credit(CursorAdmission::ANY)
                .unwrap()
                .expect("the failed turn's continuation");
            assert_eq!(second.x_correlation_id, first.x_correlation_id);
            assert_eq!(second.turn_index, 1);
            assert!(second.is_final_turn);
            cursor.on_settled(&second, kind);
            let wrapped = cursor
                .next_credit(CursorAdmission::ANY)
                .unwrap()
                .expect("the corpus walk wraps");
            assert_eq!(
                wrapped.turn_index, 0,
                "{kind:?}: the final turn releases nothing, so the next draw is a new session"
            );
        }
    }

    /// A worker loss releases nothing: its parked continuation died with the
    /// fenced incarnation, so the next draw is a new session rather than a turn
    /// a replacement group could not continue.
    #[test]
    fn a_worker_loss_ends_the_conversation_it_settled() {
        let mut cursor = CorpusConversationCursor::with_turn_counts(vec![2]);
        let first = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("conversation 0 turn 0");
        assert!(!first.is_final_turn);
        cursor.on_settled(&first, CreditReturnKind::WorkerLoss);
        let next = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("the corpus walk advances");
        assert_eq!(
            next.turn_index, 0,
            "a lost worker's session is not continued"
        );
    }

    /// A truncation-ended session releases nothing even though its terminal is
    /// `Normal`: the oracle's endpoint-exact output-cap signal ends the
    /// conversation, and the issuer already released the session slot.
    #[test]
    fn a_truncation_ended_session_releases_no_continuation() {
        let mut cursor = CorpusConversationCursor::with_turn_counts(vec![2]);
        let first = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("conversation 0 turn 0");
        assert!(!first.is_final_turn);
        cursor.on_settled_with_detail(
            &first,
            CreditReturnKind::Normal,
            aiperf_workloads::routing::events::ReturnDetail {
                end_conversation_on_truncation: true,
                ..Default::default()
            },
        );
        let next = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("the corpus walk advances");
        assert_eq!(next.turn_index, 0, "the truncated session is not continued");
    }

    /// Walking one four-turn conversation to its end from a mixed corpus, so
    /// the whole release chain is exercised rather than only its first link.
    #[test]
    fn a_long_conversation_in_a_mixed_corpus_runs_every_turn_exactly_once() {
        let mut cursor = CorpusConversationCursor::with_turn_counts(vec![1, 1, 4]);
        // Draws 0 and 1 are single-turn conversations, so their settlement is
        // final and releases nothing; draw 2 is the four-turn conversation.
        for _ in 0..2 {
            let credit = cursor
                .next_credit(CursorAdmission::ANY)
                .unwrap()
                .expect("a draw");
            assert!(credit.is_final_turn);
            cursor.on_settled(&credit, CreditReturnKind::Failed);
        }
        let mut credit = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("conversation 2");
        assert_eq!(credit.conversation_index, 2);
        let session = credit.x_correlation_id.clone();
        let mut turns = vec![credit.turn_index];
        while !credit.is_final_turn {
            cursor.on_settled(&credit, CreditReturnKind::Normal);
            credit = cursor
                .next_credit(CursorAdmission::ANY)
                .unwrap()
                .expect("a continuation");
            assert_eq!(
                credit.x_correlation_id, session,
                "a continuation must keep the session identity the sticky binding is keyed on"
            );
            turns.push(credit.turn_index);
        }
        assert_eq!(turns, vec![0, 1, 2, 3], "conversation 2 is a four-turn one");
    }

    /// The corpus walk wraps, and a wrapped draw must pick up the turn count of
    /// the conversation it actually lands on — the vector is indexed by the
    /// absolute draw position the credit carries, which is what the worker
    /// group's position-addressed source resolves.
    #[test]
    fn a_wrapped_draw_takes_the_turn_count_of_the_conversation_it_lands_on() {
        let mut cursor = CorpusConversationCursor::with_turn_counts(vec![3, 1]);
        let drawn: Vec<PlannedCredit> = (0..4)
            .map(|_| cursor.next_credit(CursorAdmission::ANY).unwrap().unwrap())
            .collect();
        assert_eq!(
            drawn
                .iter()
                .map(|credit| (credit.conversation_index, credit.is_final_turn))
                .collect::<Vec<_>>(),
            vec![(0, false), (1, true), (0, false), (1, true)]
        );
    }

    #[test]
    fn an_unplaced_credit_is_drawn_again_before_any_new_work() {
        let mut cursor = CorpusConversationCursor::uniform(8, 1);
        let first = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("a draw");
        cursor.return_unplaced(first.clone());
        assert_eq!(
            cursor
                .next_credit(CursorAdmission::ANY)
                .unwrap()
                .expect("the returned draw"),
            first,
            "a credit the router could not place must not be silently dropped"
        );
    }

    type AgenticTestIssuer = ControllerCreditIssuer<
        LoopbackCommandSink,
        super::super::super::agentic_routing::AgenticRelayCursor,
    >;
    type AgenticCommands = tokio::sync::mpsc::UnboundedSender<
        super::super::super::agentic_routing::AgenticIssuerCommand,
    >;
    type AgenticSettlements = tokio::sync::mpsc::UnboundedReceiver<
        super::super::super::agentic_routing::AgenticSettlement,
    >;

    /// A controller whose cursor relays settlements to an agentic driver.
    fn agentic_controller(
        worker_group_count: u32,
    ) -> (
        AgenticTestIssuer,
        LoopbackEventSource,
        Vec<LoopbackWorkerGroupCredits>,
        AgenticCommands,
        super::super::super::agentic_routing::AgenticIssuerLink,
        AgenticSettlements,
    ) {
        let clock = NonvirtualPausedClock::new();
        let (transport, ends) = LoopbackCreditTransport::pair(worker_group_count);
        let (sink, source) = transport.split();
        let router = ControllerCreditRouter::new(worker_group_count, clock.clone());
        let dispatcher = ControllerCreditDispatcher::new(router, sink);
        let (command_tx, command_rx) = tokio::sync::mpsc::unbounded_channel();
        let (settlement_tx, settlement_rx) = tokio::sync::mpsc::unbounded_channel();
        let (phase_acknowledged, _) = tokio::sync::watch::channel(None);
        let issuer = ControllerCreditIssuer::new(
            dispatcher,
            super::super::super::agentic_routing::AgenticRelayCursor::new(settlement_tx.clone()),
            clock,
        );
        (
            issuer,
            source,
            ends,
            command_tx,
            super::super::super::agentic_routing::AgenticIssuerLink {
                commands: command_rx,
                settlements: settlement_tx,
                phase_acknowledged,
            },
            settlement_rx,
        )
    }

    fn agentic_node(
        ordinal: u128,
    ) -> Box<aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity> {
        Box::new(
            aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity {
                request_uuid: uuid::Uuid::from_u128(ordinal + 1),
                template_id: format!("trace-{ordinal}"),
                session_id: format!("session-{ordinal}"),
                request_correlation_id: format!("request-{ordinal}"),
                turn_index: 0,
                num_turns: 2,
                max_output_tokens: 8,
                input_length: 64,
                session_values: Vec::new(),
                agent_depth: 0,
                is_spawn: false,
                parent_correlation_id: None,
                root_correlation_id: Some("root".into()),
                cache_bust_marker: None,
                cache_bust_target: None,
                // Nodes 0..4 belong to lowered phase 0, the rest to phase 1.
                phase_index: if ordinal < 4 { 0 } else { 1 },
                body_digest: [0; 32],
                outside_slice: false,
                slice_lane: None,
                output_token_limit_override: None,
            },
        )
    }

    /// Agentic nodes are routed one credit per node — each with its own
    /// routing key, never a whole-trace credit — placed across the topology,
    /// stamped with dense global ordinals and per-phase indices, and every
    /// settlement reaches the driver keyed by the node's request uuid. Each
    /// phase boundary is broadcast exactly once, after its nodes settled.
    #[tokio::test(start_paused = true)]
    async fn agentic_nodes_route_one_credit_per_node_and_settle_back_to_the_driver() {
        use super::super::super::agentic_routing::AgenticIssuerCommand;
        tokio::task::LocalSet::new()
            .run_until(async {
                let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                let (mut issuer, mut source, ends, commands, mut link, mut settlements) =
                    agentic_controller(3);
                for (worker_group_id, end) in ends.into_iter().enumerate() {
                    tokio::task::spawn_local(scripted_worker_group(
                        worker_group_id as u32,
                        end,
                        Answer::Return(CreditReturnKind::Normal),
                        log.clone(),
                    ));
                }
                issuer
                    .await_worker_groups(&mut source, 3, REGISTRATION_DEADLINE_NS)
                    .await
                    .expect("every worker group reports its lane up");
                commands
                    .send(AgenticIssuerCommand::PhaseStarted(0))
                    .unwrap();
                for ordinal in 0..4 {
                    commands
                        .send(AgenticIssuerCommand::Issue(agentic_node(ordinal)))
                        .unwrap();
                }
                commands.send(AgenticIssuerCommand::PhaseEnded(0)).unwrap();
                commands
                    .send(AgenticIssuerCommand::PhaseStarted(1))
                    .unwrap();
                for ordinal in 4..6 {
                    commands
                        .send(AgenticIssuerCommand::Issue(agentic_node(ordinal)))
                        .unwrap();
                }
                commands.send(AgenticIssuerCommand::PhaseEnded(1)).unwrap();
                commands.send(AgenticIssuerCommand::Finished).unwrap();
                let outcome = issuer
                    .run_agentic(
                        &mut source,
                        &[IssuerPhase::default(), IssuerPhase::default()],
                        &mut link,
                    )
                    .await
                    .expect("both agentic phases complete");
                assert_eq!(outcome.issued, 6);
                assert_eq!(outcome.terminals.normal, 6);
                assert!(outcome.placements.len() > 1, "nodes spread across groups");
                let log = log.borrow();
                assert_eq!(log.len(), 6);
                let mut ordinals: Vec<u64> = log.iter().map(|(_, d)| d.dispatch_ordinal).collect();
                ordinals.sort_unstable();
                assert_eq!(ordinals, (0..6).collect::<Vec<_>>());
                for (_, dispatch) in log.iter() {
                    let node = dispatch
                        .agentic
                        .as_deref()
                        .expect("every credit names its node");
                    assert_eq!(
                        dispatch.x_correlation_id.as_str(),
                        node.request_uuid.to_string(),
                        "routing key is the node, never a session or trace"
                    );
                    assert!(dispatch.is_final_turn, "no sticky binding outlives a node");
                    assert_eq!(dispatch.turn_index, 0);
                }
                let mut phase_indices: Vec<u64> =
                    log.iter().map(|(_, d)| d.phase_credit_index).collect();
                phase_indices.sort_unstable();
                assert_eq!(phase_indices, vec![0, 0, 1, 1, 2, 3]);
                let mut settled = Vec::new();
                while let Ok(settlement) = settlements.try_recv() {
                    settled.push(settlement.uuid);
                }
                settled.sort();
                assert_eq!(
                    settled,
                    (0..6)
                        .map(|ordinal| uuid::Uuid::from_u128(ordinal + 1))
                        .collect::<Vec<_>>()
                );
            })
            .await;
    }

    /// A node outside a started phase, an out-of-order phase, and a driver
    /// that stops before every phase completed each fail closed: no node may
    /// execute under another phase's identity.
    #[tokio::test(start_paused = true)]
    async fn agentic_driver_phase_disagreements_fail_closed() {
        use super::super::super::agentic_routing::AgenticIssuerCommand;
        let scripts: [(&str, Vec<AgenticIssuerCommand>); 4] = [
            (
                "node for another phase",
                vec![
                    AgenticIssuerCommand::PhaseStarted(0),
                    AgenticIssuerCommand::Issue(agentic_node(5)),
                ],
            ),
            (
                "node outside a phase",
                vec![AgenticIssuerCommand::Issue(agentic_node(0))],
            ),
            (
                "phase out of order",
                vec![AgenticIssuerCommand::PhaseStarted(1)],
            ),
            (
                "driver stopped early",
                vec![
                    AgenticIssuerCommand::PhaseStarted(0),
                    AgenticIssuerCommand::PhaseEnded(0),
                    AgenticIssuerCommand::Finished,
                ],
            ),
        ];
        for (label, script) in scripts {
            tokio::task::LocalSet::new()
                .run_until(async {
                    let log: DispatchLog = Rc::new(RefCell::new(Vec::new()));
                    let (mut issuer, mut source, ends, commands, mut link, _settlements) =
                        agentic_controller(1);
                    for (worker_group_id, end) in ends.into_iter().enumerate() {
                        tokio::task::spawn_local(scripted_worker_group(
                            worker_group_id as u32,
                            end,
                            Answer::Return(CreditReturnKind::Normal),
                            log.clone(),
                        ));
                    }
                    issuer
                        .await_worker_groups(&mut source, 1, REGISTRATION_DEADLINE_NS)
                        .await
                        .expect("the worker group reports its lane up");
                    for command in script {
                        commands.send(command).unwrap();
                    }
                    let error = issuer
                        .run_agentic(
                            &mut source,
                            &[IssuerPhase::default(), IssuerPhase::default()],
                            &mut link,
                        )
                        .await
                        .expect_err(label);
                    assert!(
                        matches!(error, CreditIssuerError::AgenticDriver(_)),
                        "{label}: {error}"
                    );
                    assert!(log.borrow().is_empty(), "{label}: nothing may be routed");
                })
                .await;
        }
    }
}
