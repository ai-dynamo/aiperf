// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tree admission and settlement without replacing native request identities.

use std::cell::{Cell, RefCell};
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::rc::{Rc, Weak};

use crate::timing::phase::{
    PhaseProgressError, RetireError, RetireOutcome, SessionEnd, SessionRetirement,
};
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::credit::TurnIssueRefusal;
use rustc_hash::FxHashSet;
use uuid::Uuid;

use super::{CompletionHandler, ScheduledRuntime};
use aiperf_core::dispatch::turn::TurnToSend;

#[cfg(test)]
#[path = "tree_owner_tests.rs"]
mod tests;

/// A tree was not admitted; no request or session admission was committed.
#[derive(Debug)]
pub enum TreeOwnerAdmissionError {
    /// An issuance gate or stop policy refused a new tree.
    Refused(TurnIssueRefusal),
    /// The runtime already owns this root identity.
    DuplicateRoot,
    /// A checked counter or phase admission failed.
    Progress(PhaseProgressError),
}

impl Display for TreeOwnerAdmissionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(reason) => write!(f, "tree owner admission refused: {reason}"),
            Self::DuplicateRoot => f.write_str("tree root already has an active owner"),
            Self::Progress(error) => write!(f, "tree owner admission: {error}"),
        }
    }
}

impl Error for TreeOwnerAdmissionError {}

impl From<PhaseProgressError> for TreeOwnerAdmissionError {
    fn from(error: PhaseProgressError) -> Self {
        match error {
            PhaseProgressError::TreeAdmissionClosed => {
                Self::Refused(TurnIssueRefusal::StopCondition)
            }
            error => Self::Progress(error),
        }
    }
}

/// Whether closing an owner retired it immediately or awaits callback settlement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeOwnerCloseStatus {
    /// Accepted callbacks still hold the owner; the last settlement retires it.
    Pending,
    /// Retirement completed, including both worker and phase accounting.
    Retired(Result<RetireOutcome, RetireError>),
}

/// Facts committed by one successful native tree-turn admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeTurnAdmission {
    /// The actual counter increment consumed the phase's final credit.
    pub is_final_credit: bool,
}

/// One admitted tree, including a rootless tree with zero remaining root turns.
///
/// The workload retains this lease while member streams or dispatch timers remain.
/// Closing never rewrites a native turn. In-flight callbacks retain their own
/// settlement lease so an explicit close or an abort cannot retire them early.
pub struct TreeSessionLease {
    runtime: Weak<ScheduledRuntime>,
    state: Rc<TreeOwnerState>,
}

impl TreeSessionLease {
    /// The existing runtime root identity supplied at admission.
    pub fn root_uuid(&self) -> Uuid {
        self.state.root_uuid
    }

    /// Whether every accepted callback has settled its tree hold.
    pub fn is_idle(&self) -> bool {
        self.state.in_flight.get() == 0
    }

    /// Close after all logical member and dispatch-timer work has ended.
    pub fn close(self, end: SessionEnd) -> TreeOwnerCloseStatus {
        if !self.state.retired.get() && self.state.end.get().is_none() {
            self.state.end.set(Some(end));
        }
        self.state.try_retire(&self.runtime);
        self.state
            .retire_result
            .get()
            .map_or(TreeOwnerCloseStatus::Pending, TreeOwnerCloseStatus::Retired)
    }
}

impl Drop for TreeSessionLease {
    fn drop(&mut self) {
        if !self.state.retired.get() && self.state.end.get().is_none() {
            self.state.end.set(Some(SessionEnd::Aborted));
        }
        self.state.try_retire(&self.runtime);
    }
}

pub struct TreeOwnerState {
    root_uuid: Uuid,
    root_id: String,
    planned_root_turns: u64,
    issued_root_turns: Cell<u64>,
    in_flight: Cell<u64>,
    members: RefCell<FxHashSet<String>>,
    end: Cell<Option<SessionEnd>>,
    retired: Cell<bool>,
    retire_result: Cell<Option<Result<RetireOutcome, RetireError>>>,
}

impl TreeOwnerState {
    fn try_retire(&self, runtime: &Weak<ScheduledRuntime>) {
        if self.retired.get() || self.in_flight.get() != 0 {
            return;
        }
        let Some(end) = self.end.get() else {
            return;
        };
        self.retired.set(true);
        let result = runtime.upgrade().map_or_else(
            || Ok(RetireOutcome::default()),
            |runtime| {
                let mut members = std::mem::take(&mut *self.members.borrow_mut())
                    .into_iter()
                    .collect::<Vec<_>>();
                members.sort_unstable();
                for member in members {
                    runtime.active_session_numbers.borrow_mut().remove(&member);
                    runtime.session_url_indices.borrow_mut().remove(&member);
                    runtime.owner_sessions.borrow_mut().remove(&member);
                    runtime.tree_member_owners.borrow_mut().remove(&member);
                    runtime.dispatcher.close_session(&member);
                }
                runtime.tree_owners.borrow_mut().remove(&self.root_uuid);
                let retirement = SessionRetirement {
                    session_id: &self.root_id,
                    planned: self.planned_root_turns,
                    issued: self.issued_root_turns.get(),
                    end,
                };
                let worker = runtime.counter.borrow_mut().retire_tree_owner(
                    retirement.planned,
                    retirement.issued,
                    &runtime.stop,
                );
                let observer = runtime.turn_lifecycle_observer.borrow().clone();
                let phase = observer
                    .as_ref()
                    .map_or(Ok(RetireOutcome::default()), |observer| {
                        observer.on_tree_owner_retired(&retirement)
                    });
                let result = worker.and_then(|mut outcome| {
                    outcome.is_sending_complete |= phase?.is_sending_complete;
                    Ok(outcome)
                });
                match result {
                    Ok(outcome) if outcome.is_sending_complete => {
                        runtime.stop_reached.notify_waiters();
                    }
                    Err(error) => runtime.record_session_retire_error(error),
                    _ => {}
                }
                result
            },
        );
        self.retire_result.set(Some(result));
    }
}

struct TreeInFlight {
    runtime: Weak<ScheduledRuntime>,
    state: Rc<TreeOwnerState>,
    accepted: Rc<Cell<bool>>,
    settled: bool,
}

impl Drop for TreeInFlight {
    fn drop(&mut self) {
        if self.accepted.get() && !self.settled {
            self.state.end.set(Some(SessionEnd::Aborted));
        }
        self.state.in_flight.set(self.state.in_flight.get() - 1);
        self.state.try_retire(&self.runtime);
    }
}

impl ScheduledRuntime {
    /// Admit one tree using its existing identity and original remaining root plan.
    pub fn try_open_tree_owner(
        self: &Rc<Self>,
        root_uuid: Uuid,
        remaining_root_turns: u64,
    ) -> Result<TreeSessionLease, TreeOwnerAdmissionError> {
        let root_id = root_uuid.to_string();
        if self.tree_member_owners.borrow().contains_key(&root_id)
            || self
                .tree_owners
                .borrow()
                .get(&root_uuid)
                .and_then(Weak::upgrade)
                .is_some()
        {
            return Err(TreeOwnerAdmissionError::DuplicateRoot);
        }
        if let Some(reason) = self.refusal(true, TurnAccounting::Session) {
            return Err(TreeOwnerAdmissionError::Refused(reason));
        }
        self.counter
            .borrow_mut()
            .admit_tree_owner(remaining_root_turns, &self.stop)
            .map_err(TreeOwnerAdmissionError::from)?;
        let observer = self.turn_lifecycle_observer.borrow().clone();
        if let Some(observer) = observer
            && let Err(error) = observer.on_tree_owner_admitted(remaining_root_turns)
        {
            let rollback = self
                .counter
                .borrow_mut()
                .rollback_tree_owner(remaining_root_turns);
            if let Err(rollback) = rollback {
                self.record_fatal_error(anyhow::anyhow!(rollback));
                return Err(TreeOwnerAdmissionError::Progress(rollback));
            }
            return Err(TreeOwnerAdmissionError::from(error));
        }
        let state = Rc::new(TreeOwnerState {
            root_uuid,
            root_id: root_id.clone(),
            planned_root_turns: remaining_root_turns,
            issued_root_turns: Cell::new(0),
            in_flight: Cell::new(0),
            members: RefCell::new(FxHashSet::from_iter([root_id.clone()])),
            end: Cell::new(None),
            retired: Cell::new(false),
            retire_result: Cell::new(None),
        });
        self.tree_member_owners
            .borrow_mut()
            .insert(root_id, root_uuid);
        self.tree_owners
            .borrow_mut()
            .insert(root_uuid, Rc::downgrade(&state));
        Ok(TreeSessionLease {
            runtime: Rc::downgrade(self),
            state,
        })
    }

    /// Whether a tree turn can enter a workload-owned pre-send queue now.
    /// This does not number a credit, select a route, invoke issue observers,
    /// or reserve a wire request. The send path rechecks these authorities.
    pub fn can_admit_tree_turn(
        self: &Rc<Self>,
        owner: &TreeSessionLease,
        turn: &TurnToSend,
    ) -> bool {
        let accounting = if turn.x_correlation_id == owner.state.root_id {
            TurnAccounting::OwnedRoot
        } else {
            TurnAccounting::DagChild
        };
        self.tree_turn_has_valid_owner(owner, turn) && self.refusal(false, accounting).is_none()
    }

    fn tree_turn_has_valid_owner(
        self: &Rc<Self>,
        owner: &TreeSessionLease,
        turn: &TurnToSend,
    ) -> bool {
        let state = &owner.state;
        if !Weak::ptr_eq(&owner.runtime, &Rc::downgrade(self)) {
            return false;
        }
        if state.retired.get()
            || state.end.get().is_some()
            || turn.x_correlation_id != turn.session.x_correlation_id
            || turn.conversation_id != turn.session.conversation_id
            || self
                .tree_member_owners
                .borrow()
                .get(&turn.x_correlation_id)
                .is_some_and(|root| *root != state.root_uuid)
        {
            return false;
        }
        let root = turn.x_correlation_id == state.root_id;
        if root {
            turn.agent_depth == 0
                && turn.parent_correlation_id.is_none()
                && turn
                    .root_correlation_id
                    .as_deref()
                    .is_none_or(|id| id == state.root_id)
                && state.issued_root_turns.get() < state.planned_root_turns
        } else {
            turn.agent_depth > 0
                && turn.parent_correlation_id.is_some()
                && turn.root_correlation_id.as_deref() == Some(state.root_id.as_str())
        }
    }

    /// Issue an unchanged native request under its tree's independent lifetime.
    /// `None` is refusal; `Some` records admission even for the final credit.
    pub fn issue_tree_turn(
        self: &Rc<Self>,
        owner: &TreeSessionLease,
        mut turn: TurnToSend,
        scheduled_ns: i64,
        user_id: Option<u64>,
        on_complete: CompletionHandler,
    ) -> Option<TreeTurnAdmission> {
        if !self.tree_turn_has_valid_owner(owner, &turn) {
            return None;
        }
        let state = &owner.state;
        let root = turn.x_correlation_id == state.root_id;
        let Some(in_flight) = state.in_flight.get().checked_add(1) else {
            self.record_fatal_error(anyhow::anyhow!("tree in-flight request count overflow"));
            return None;
        };
        turn.accounting = if root {
            TurnAccounting::OwnedRoot
        } else {
            TurnAccounting::DagChild
        };
        self.tree_member_owners
            .borrow_mut()
            .insert(turn.x_correlation_id.clone(), state.root_uuid);
        state
            .members
            .borrow_mut()
            .insert(turn.x_correlation_id.clone());
        self.owner_sessions
            .borrow_mut()
            .insert(turn.x_correlation_id.clone());
        state.in_flight.set(in_flight);
        let accepted = Rc::new(Cell::new(false));
        let hold = TreeInFlight {
            runtime: Rc::downgrade(self),
            state: state.clone(),
            accepted: accepted.clone(),
            settled: false,
        };
        let issued = self
            .issue_turn_internal_with_owner(
                turn,
                scheduled_ns,
                user_id,
                Box::new(|_| {}),
                Box::new(move |credit, outcome| {
                    Box::pin(async move {
                        let mut hold = hold;
                        on_complete(credit, outcome).await;
                        hold.settled = true;
                    })
                }),
                None,
                None,
                None,
                Some(state),
                None,
            )
            .ok();
        // Issuance is synchronous on this loop; callbacks cannot run before this commit.
        if issued.is_some() {
            accepted.set(true);
            if root {
                state
                    .issued_root_turns
                    .set(state.issued_root_turns.get() + 1);
            }
        }
        issued
    }
}
