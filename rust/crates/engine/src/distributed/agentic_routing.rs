// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-owned routing of trajectory-engine `agentic_replay` (legacy WEKA
//! and `dag_jsonl`, the AgentPerf v2 loop included), node by node.
//!
//! # Shape
//!
//! ```text
//! agentic driver (unchanged) ── ScheduledRuntime + CreditPlacement
//!        │ send_credit(TurnToSend)
//!        ▼
//! AgenticCreditBridge ── Issue(node identity) ──▶ ControllerCreditIssuer::run_agentic
//!        ▲                                            │ route + send (credit protocol v12)
//!        │ settlement(uuid, kind)                     ▼
//!        └──────────── AgenticRelayCursor ◀── Return ── worker group (rebuilds + records)
//! ```
//!
//! The controller owns scheduling state only: the lane plan, recycle roots,
//! sampler draws, warmup handoff state and join gates all stay inside the one
//! agentic driver, exactly as in a single-process run. Each turn the driver
//! issues becomes one node-level credit naming its
//! [`AgenticTurnIdentity`]; it is routed with a per-request routing key and
//! `is_final_turn`, so no sticky session binding outlives it and placement is
//! decided node by node. The executing worker group rebuilds the body and owns
//! the record.
//!
//! A loop scenario (AgentPerf v2) needs nothing more: the driver stamps each
//! node's loop-slice marks when it builds it, the node identity carries them
//! to the worker group's record, and every worker group's return settles here
//! and reaches the driver's loop finish (`observe_loop_return`).
//!
//! A node credit is never a whole-trace graph credit: graph and agent lanes
//! refuse it, and an agentic phase refuses every other kind.
//!
//! # What the controller learns back
//!
//! The terminal kind plus the worker group's context-overflow classification
//! and completion-error evidence, carried separately from the kind because a
//! transport may report them independently. The driver reads all three
//! (overflow ends a member's chain; unknown child evidence is fatal); the reply
//! text is never read because agentic datasets carry authored responses.
//!
//! # Cancellation
//!
//! The runtime abandons a routed turn only through its per-credit token (a
//! phase deadline with no grace, grace expiry, a fatal driver stop). The bridge
//! watches every node's token and cancels exactly that node on its worker group
//! ([`AgenticIssuerCommand::CancelNode`]), so it stops when a single process's
//! would and is recorded the same way: as a cancelled request, or as completed
//! if its reply won the race.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;
use tokio::sync::{mpsc, watch};
use uuid::Uuid;

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::{ReplayTerminalStatus, RequestObserver};
use aiperf_core::model::exchange::measure::observe::CompletionError;
use aiperf_core::model::exchange::measure::{
    ModelResponseMetadata, RequestTrace, TurnDispatchOutcome,
};
use aiperf_core::request_execution::credit::{CreditCancellation, CreditResponses};
use aiperf_core::request_execution::dispatch::CreditReportOrigin;
use aiperf_workloads::routing::events::CreditReturnKind;
use aiperf_workloads::routing::ids::CorrelationId;
use aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity;
use aiperf_workloads::scheduling::scheduled::{
    TurnCreditReport, TurnCreditReportKind, TurnCreditTransport, TurnDispatcher,
};
use aiperf_workloads::timing::phase::PhaseObserver;
use aiperf_workloads::timing::phase::{PhaseBranchStats, PhaseConfig, PhaseStats};

use super::credit::issuer::{
    ConversationCursor, CreditIssuerError, CursorAdmission, PlannedCredit,
};

/// What the controller's agentic driver asks of the credit issuer, in the order
/// it happened on the driver's single thread.
#[derive(Debug)]
pub(crate) enum AgenticIssuerCommand {
    /// The driver began executing phase `phase`.
    PhaseStarted(u32),
    /// Route one node.
    Issue(Box<AgenticTurnIdentity>),
    /// The driver's phase `phase` completed: every node it issued has settled.
    PhaseEnded(u32),
    /// The driver abandoned every routed node (run-wide teardown); each is
    /// still returned with a terminal.
    CancelAll,
    /// The driver abandoned one routed node: its per-credit token was
    /// cancelled (phase deadline or grace expiry, a fatal driver stop). The
    /// executing worker group cancels it, exactly as a single process's
    /// placement would.
    CancelNode(Uuid),
    /// The driver ran every phase to completion and will issue nothing more.
    Finished,
    /// The bridge could not turn a built turn into a node. The runtime would
    /// settle it as a local failure that no record captures, so the issuer
    /// fails the run with this cause instead.
    Fault(String),
}

/// One routed node's terminal, as the issuer settled it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct AgenticSettlement {
    /// The node's request identity.
    pub uuid: Uuid,
    /// How it terminated.
    pub kind: CreditReturnKind,
    /// What the executing worker group reported beyond the kind.
    pub detail: aiperf_workloads::routing::events::ReturnDetail,
}

/// The issuer's end of the controller's agentic link.
pub(crate) struct AgenticIssuerLink {
    pub commands: mpsc::UnboundedReceiver<AgenticIssuerCommand>,
    pub settlements: mpsc::UnboundedSender<AgenticSettlement>,
    /// The lowered phase index, published only after its boundary and warmup
    /// barrier complete successfully.
    pub phase_acknowledged: watch::Sender<Option<u32>>,
}

/// Build the two ends of the link between the controller's agentic driver and
/// its credit issuer.
///
/// Both channels are unbounded deliberately and safely: both ends run on the
/// controller's one `LocalSet` thread, and each backlog is bounded by the
/// driver's own in-flight node count, which its lane plan already bounds.
pub(crate) fn agentic_link(clock: Rc<dyn Clock>) -> (Rc<AgenticCreditBridge>, AgenticIssuerLink) {
    let (command_tx, command_rx) = mpsc::unbounded_channel();
    let (settlement_tx, settlement_rx) = mpsc::unbounded_channel();
    let (phase_acknowledged, phase_acknowledgements) = watch::channel(None);
    (
        Rc::new(AgenticCreditBridge {
            commands: command_tx,
            settlements: tokio::sync::Mutex::new(settlement_rx),
            issued_ns: RefCell::new(HashMap::new()),
            cancel_watchers: RefCell::new(HashMap::new()),
            active_phase: Rc::new(Cell::new(None)),
            phase_acknowledged: phase_acknowledgements,
            clock,
        }),
        AgenticIssuerLink {
            commands: command_rx,
            settlements: settlement_tx,
            phase_acknowledged,
        },
    )
}

/// The agentic driver's dispatcher on the controller: every turn routes as a
/// node credit; nothing executes or records here.
pub(crate) struct AgenticCreditBridge {
    commands: mpsc::UnboundedSender<AgenticIssuerCommand>,
    // One reader (the run's `CreditReturnDemux`); an async mutex because the
    // receive is held across its await.
    settlements: tokio::sync::Mutex<mpsc::UnboundedReceiver<AgenticSettlement>>,
    issued_ns: RefCell<HashMap<Uuid, i64>>,
    /// One local task per routed node waiting on its per-credit token; aborted
    /// when the node settles.
    cancel_watchers: RefCell<HashMap<Uuid, tokio::task::JoinHandle<()>>>,
    /// The driver's current lowered phase, stamped onto every node so a
    /// worker group can refuse a node for any other phase.
    active_phase: Rc<Cell<Option<u32>>>,
    phase_acknowledged: watch::Receiver<Option<u32>>,
    clock: Rc<dyn Clock>,
}

impl AgenticCreditBridge {
    /// Receive acknowledgements after each issuer phase boundary and warmup
    /// barrier, so the successor lifecycle cannot start early.
    pub(crate) fn phase_acknowledgements(&self) -> watch::Receiver<Option<u32>> {
        self.phase_acknowledged.clone()
    }

    /// Observe the driver's phase lifecycle so the issuer can bound each
    /// phase's nodes and announce its boundary to every worker group.
    pub(crate) fn phase_observer(self: &Rc<Self>) -> Rc<dyn PhaseObserver> {
        Rc::new(AgenticPhaseObserver {
            commands: self.commands.clone(),
            active_phase: self.active_phase.clone(),
            failed: Cell::new(false),
        })
    }

    /// Tell the issuer the driver completed every phase successfully.
    pub(crate) fn finish(&self) {
        let _ = self.commands.send(AgenticIssuerCommand::Finished);
    }

    fn outcome(
        &self,
        uuid: Uuid,
        kind: CreditReturnKind,
        detail: aiperf_workloads::routing::events::ReturnDetail,
    ) -> TurnDispatchOutcome {
        let end_ns = self.clock.now_ns();
        let start_ns = self
            .issued_ns
            .borrow_mut()
            .remove(&uuid)
            .unwrap_or_else(|| {
                // The issuer settles each routed node exactly once, so a missing
                // start is a bookkeeping fault worth naming, not a zero duration.
                tracing::warn!(
                    component = "agentic_routing",
                    %uuid,
                    "agentic node settled with no recorded routing instant; its controller-side \
                     duration is unknown"
                );
                end_ns
            });
        let (terminal, kind_evidence, error_kind) = match kind {
            CreditReturnKind::Normal => (
                ReplayTerminalStatus::Completed,
                CompletionError::Absent,
                None,
            ),
            CreditReturnKind::Cancelled => (
                ReplayTerminalStatus::Canceled,
                CompletionError::Absent,
                Some("dispatch_cancelled"),
            ),
            CreditReturnKind::Failed => (
                ReplayTerminalStatus::Failed,
                CompletionError::Present,
                Some("worker_group_failed"),
            ),
            CreditReturnKind::WorkerLoss => (
                ReplayTerminalStatus::Failed,
                CompletionError::Present,
                Some("worker_group_lost"),
            ),
            CreditReturnKind::Duplicate => (
                ReplayTerminalStatus::Failed,
                CompletionError::Present,
                Some("duplicate_return"),
            ),
        };
        // The worker group's own evidence wins; a terminal minted without an
        // executed response (worker loss, a lane-side cancel) falls back to
        // what its kind implies.
        let completion_error = match detail.completion_error {
            aiperf_workloads::routing::events::CompletionEvidence::Unreported => kind_evidence,
            aiperf_workloads::routing::events::CompletionEvidence::Unknown => {
                CompletionError::Unknown
            }
            aiperf_workloads::routing::events::CompletionEvidence::Absent => {
                CompletionError::Absent
            }
            aiperf_workloads::routing::events::CompletionEvidence::Present => {
                CompletionError::Present
            }
        };
        TurnDispatchOutcome {
            completion_error,
            chat_capture: None,
            start_ns,
            end_ns,
            last_content_ns: None,
            terminal,
            response_text: String::new(),
            model_response: ModelResponseMetadata {
                error_kind: error_kind.map(str::to_owned),
                error_message: error_kind
                    .map(|kind| format!("agentic node settled on its worker group as {kind}")),
                context_overflow: detail.context_overflow,
                truncated: detail.end_conversation_on_truncation,
                ..ModelResponseMetadata::default()
            },
            prompt_tokens: None,
            completion_tokens: None,
            http: RequestTrace::default(),
        }
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for AgenticCreditBridge {
    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        bail!(
            "controller-owned agentic replay routes every turn to a worker group as a node \
             credit; it never dispatches a request on the controller"
        )
    }

    fn credit_transport(&self) -> Option<&dyn TurnCreditTransport> {
        Some(self)
    }
}

#[async_trait(?Send)]
impl TurnCreditTransport for AgenticCreditBridge {
    fn send_credit(
        &self,
        turn: TurnToSend,
        cancellation: CreditCancellation,
        responses: CreditResponses,
    ) -> Result<()> {
        // The agentic driver attaches no live response observer to any turn
        // (it reads authored responses), and no user option adds one; this is
        // an internal invariant, not a user-reachable refusal.
        if responses.is_requested() {
            bail!(
                "internal invariant violated: the controller's agentic driver attached a live \
                 response observer, which controller-owned agentic routing does not relay"
            );
        }
        let node = self
            .active_phase
            .get()
            .ok_or_else(|| {
                anyhow!("the controller's agentic driver issued a node outside a started phase")
            })
            .and_then(|phase| AgenticTurnIdentity::from_built_turn(&turn, phase));
        let node = match node {
            Ok(node) => node,
            Err(error) => {
                // The runtime settles a refused send as a local failure, which
                // the controller never records: fail the run instead of
                // letting it complete with this node silently missing.
                let _ = self.commands.send(AgenticIssuerCommand::Fault(format!(
                    "the controller could not route agentic node {}: {error:#}",
                    turn.uuid
                )));
                return Err(error);
            }
        };
        let uuid = node.request_uuid;
        self.issued_ns
            .borrow_mut()
            .insert(uuid, self.clock.now_ns());
        self.commands
            .send(AgenticIssuerCommand::Issue(Box::new(node)))
            .map_err(|_| anyhow!("the controller's credit issuer is no longer accepting nodes"))?;
        // The runtime abandons a routed turn only through its per-credit
        // token (phase grace expiry, a fatal driver stop). Watch it and cancel
        // exactly this node on its worker group; the watcher is aborted once
        // the node settles.
        if cancellation.is_cancellable() {
            let commands = self.commands.clone();
            let watcher = tokio::task::spawn_local(async move {
                cancellation.cancelled().await;
                let _ = commands.send(AgenticIssuerCommand::CancelNode(uuid));
            });
            self.cancel_watchers.borrow_mut().insert(uuid, watcher);
        }
        Ok(())
    }

    async fn next_credit_report(&self) -> Option<TurnCreditReport> {
        let settlement = self.settlements.lock().await.recv().await?;
        if let Some(watcher) = self.cancel_watchers.borrow_mut().remove(&settlement.uuid) {
            watcher.abort();
        }
        Some(TurnCreditReport {
            uuid: settlement.uuid,
            kind: TurnCreditReportKind::CreditReturn(Box::new(Ok(self.outcome(
                settlement.uuid,
                settlement.kind,
                settlement.detail,
            )))),
            // A settlement is the executing worker group's own terminal relayed
            // back to the controller; this bridge never synthesizes one.
            origin: CreditReportOrigin::Worker,
        })
    }

    fn cancel_credits(&self) {
        // A closed issuer has already retired every worker group, which fails
        // whatever they held; there is nothing left to cancel.
        let _ = self.commands.send(AgenticIssuerCommand::CancelAll);
    }

    fn local_worker_losses(&self) -> u64 {
        0
    }
}

/// Forwards the driver's phase boundaries to the issuer.
struct AgenticPhaseObserver {
    commands: mpsc::UnboundedSender<AgenticIssuerCommand>,
    active_phase: Rc<Cell<Option<u32>>>,
    failed: Cell<bool>,
}

impl AgenticPhaseObserver {
    fn send(&self, command: AgenticIssuerCommand) {
        if self.commands.send(command).is_err() && !self.failed.replace(true) {
            tracing::debug!(
                component = "agentic_routing",
                "phase boundary after the controller's issuer stopped; ignored"
            );
        }
    }
}

impl PhaseObserver for AgenticPhaseObserver {
    fn on_phase_start(&self, config: &PhaseConfig, _stats: PhaseStats) {
        let phase = u32::try_from(config.phase_index).unwrap_or(u32::MAX);
        self.active_phase.set(Some(phase));
        self.send(AgenticIssuerCommand::PhaseStarted(phase));
    }

    fn on_progress(&self, _stats: PhaseStats) {}

    fn on_sending_complete(&self, _stats: PhaseStats) {}

    fn on_phase_complete(&self, stats: PhaseStats, _branch_stats: Option<PhaseBranchStats>) {
        self.active_phase.set(None);
        self.send(AgenticIssuerCommand::PhaseEnded(
            u32::try_from(stats.phase_index).unwrap_or(u32::MAX),
        ));
    }
}

/// The issuer's cursor under agentic routing: it plans nothing itself (the
/// driver does) and relays every settlement back to the driver.
pub(crate) struct AgenticRelayCursor {
    settlements: mpsc::UnboundedSender<AgenticSettlement>,
}

impl AgenticRelayCursor {
    pub(crate) fn new(settlements: mpsc::UnboundedSender<AgenticSettlement>) -> Self {
        Self { settlements }
    }

    /// The planned credit one routed node becomes: a fresh routing key per
    /// request and a final turn, so placement is per node and no sticky binding
    /// is ever left behind.
    pub(crate) fn plan(node: Box<AgenticTurnIdentity>) -> PlannedCredit {
        PlannedCredit {
            cache_bust: None,
            x_correlation_id: CorrelationId::from(node.request_uuid.to_string()),
            conversation_index: 0,
            turn_index: 0,
            is_final_turn: true,
            agentic: Some(node),
            graph_loop: None,
        }
    }
}

impl ConversationCursor for AgenticRelayCursor {
    fn next_credit(
        &mut self,
        _admission: CursorAdmission,
    ) -> Result<Option<PlannedCredit>, CreditIssuerError> {
        Ok(None)
    }

    fn return_unplaced(&mut self, _credit: PlannedCredit) {}

    fn on_settled(&mut self, settled: &PlannedCredit, kind: CreditReturnKind) {
        self.on_settled_with_detail(
            settled,
            kind,
            aiperf_workloads::routing::events::ReturnDetail::default(),
        );
    }

    fn on_settled_with_detail(
        &mut self,
        settled: &PlannedCredit,
        kind: CreditReturnKind,
        detail: aiperf_workloads::routing::events::ReturnDetail,
    ) {
        let Some(node) = settled.agentic.as_deref() else {
            return;
        };
        if self
            .settlements
            .send(AgenticSettlement {
                uuid: node.request_uuid,
                kind,
                detail,
            })
            .is_err()
        {
            tracing::debug!(
                component = "agentic_routing",
                uuid = %node.request_uuid,
                "agentic node settled after the controller's driver stopped"
            );
        }
    }

    fn may_yield_after_a_settlement(&self) -> bool {
        false
    }
}
