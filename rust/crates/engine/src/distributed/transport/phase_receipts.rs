// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed planned-phase custody; controller accounting alone commits a signal.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use parking_lot::Mutex;
use tokio::sync::mpsc;

use super::{Inbound, WorkerGroupMessage, WorkerGroupPhaseSignal};
use crate::distributed::admitted_session::AdmittedIncarnation;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Disposition {
    Pending = 0,
    Committed = 1,
    Rejected = 2,
    Busy = 3,
    Stopped = 4,
}

#[derive(Clone)]
struct Arrival {
    incarnation: Option<AdmittedIncarnation>,
    fingerprint: [u8; 32],
    disposition: Disposition,
}

impl Arrival {
    fn is_from(&self, incarnation: Option<&AdmittedIncarnation>) -> bool {
        match (self.incarnation.as_ref(), incarnation) {
            (Some(previous), Some(current)) => previous.same(current),
            (None, None) => true,
            _ => false,
        }
    }
}

struct Plan {
    phases: BTreeMap<String, usize>,
    members: usize,
    slots: Box<[Option<Arrival>]>,
    is_stopped: bool,
}

impl Plan {
    fn slot(
        &mut self,
        member: u32,
        phase: &str,
        signal: WorkerGroupPhaseSignal,
    ) -> Option<&mut Option<Arrival>> {
        let ordinal = *self.phases.get(phase)?;
        let member = usize::try_from(member).ok()?;
        if member >= self.members {
            return None;
        }
        let kind = match signal {
            WorkerGroupPhaseSignal::Ready | WorkerGroupPhaseSignal::ReadyWithBudget { .. } => 0,
            WorkerGroupPhaseSignal::Complete => 1,
            WorkerGroupPhaseSignal::Abort => 2,
            WorkerGroupPhaseSignal::WarmupEnd => 3,
        };
        self.slots
            .get_mut((ordinal * self.members + member) * 4 + kind)
    }
}

#[derive(Default)]
pub(super) struct PhaseReceipts(OnceLock<Mutex<Plan>>);

impl PhaseReceipts {
    pub(super) fn configure(
        &self,
        members: u32,
        phases: impl IntoIterator<Item = String>,
    ) -> anyhow::Result<()> {
        let members = usize::try_from(members)?;
        let mut registry = BTreeMap::new();
        for (ordinal, phase) in phases.into_iter().enumerate() {
            anyhow::ensure!(
                registry.insert(phase, ordinal).is_none(),
                "duplicate planned phase"
            );
        }
        let count = registry
            .len()
            .checked_mul(members)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("phase receipt inventory overflow"))?;
        let mut slots = Vec::new();
        slots.try_reserve_exact(count)?;
        slots.resize(count, None);
        self.0
            .set(Mutex::new(Plan {
                phases: registry,
                members,
                slots: slots.into_boxed_slice(),
                is_stopped: false,
            }))
            .map_err(|_| anyhow::anyhow!("phase receipt plan already installed"))
    }

    pub(super) fn admit(
        &self,
        message: WorkerGroupMessage,
        fingerprint: [u8; 32],
        incarnation: AdmittedIncarnation,
        sender: &mpsc::Sender<
            Result<Inbound<WorkerGroupMessage>, super::WorkerGroupTransportError>,
        >,
    ) -> Disposition {
        self.admit_with(
            message,
            fingerprint,
            Some(incarnation.clone()),
            sender,
            |message| Inbound::authenticated(incarnation, message),
        )
    }

    fn admit_with(
        &self,
        message: WorkerGroupMessage,
        fingerprint: [u8; 32],
        incarnation: Option<AdmittedIncarnation>,
        sender: &mpsc::Sender<
            Result<Inbound<WorkerGroupMessage>, super::WorkerGroupTransportError>,
        >,
        wrap: impl FnOnce(WorkerGroupMessage) -> Inbound<WorkerGroupMessage>,
    ) -> Disposition {
        let WorkerGroupMessage::PhaseSignal {
            worker_group_id,
            phase,
            signal,
        } = &message
        else {
            return Disposition::Rejected;
        };
        let Some(plan) = self.0.get() else {
            return Disposition::Rejected;
        };
        let mut plan = plan.lock();
        if plan.is_stopped {
            return Disposition::Stopped;
        }
        let Some(slot) = plan.slot(*worker_group_id, phase, *signal) else {
            return Disposition::Rejected;
        };
        if let Some(arrival) = slot
            && (arrival.disposition != Disposition::Pending
                || arrival.is_from(incarnation.as_ref()))
        {
            // Completed phase facts are run-wide: an exact successor retry must
            // not repeat already-applied accounting/hooks. A rejection stays a
            // refusal. Only uncommitted custody can move to a new incarnation.
            return if arrival.fingerprint == fingerprint {
                arrival.disposition
            } else {
                Disposition::Rejected
            };
        }
        let permit = match sender.try_reserve() {
            Ok(permit) => permit,
            Err(mpsc::error::TrySendError::Full(_)) => return Disposition::Busy,
            Err(mpsc::error::TrySendError::Closed(_)) => return Disposition::Stopped,
        };
        // Preserve a predecessor's pending slot until replacement has actual
        // queue custody; Busy/Stopped must not erase its retained origin.
        *slot = Some(Arrival {
            incarnation,
            fingerprint,
            disposition: Disposition::Pending,
        });
        permit.send(Ok(wrap(message)));
        Disposition::Pending
    }

    pub(super) fn finish(
        &self,
        member: u32,
        phase: &str,
        signal: WorkerGroupPhaseSignal,
        incarnation: Option<&AdmittedIncarnation>,
        succeeded: bool,
    ) -> anyhow::Result<()> {
        let mut plan = self
            .0
            .get()
            .ok_or_else(|| anyhow::anyhow!("phase receipt plan absent"))?
            .lock();
        anyhow::ensure!(!plan.is_stopped, "phase receipt plan stopped");
        let arrival = plan
            .slot(member, phase, signal)
            .and_then(Option::as_mut)
            .ok_or_else(|| anyhow::anyhow!("phase signal has no admitted custody"))?;
        anyhow::ensure!(
            arrival.is_from(incarnation),
            "phase signal custody incarnation changed"
        );
        anyhow::ensure!(
            arrival.disposition == Disposition::Pending,
            "phase signal already completed"
        );
        arrival.disposition = if succeeded {
            Disposition::Committed
        } else {
            Disposition::Rejected
        };
        Ok(())
    }

    pub(super) fn stop(&self) {
        if let Some(plan) = self.0.get() {
            plan.lock().is_stopped = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(member: u32, phase: &str) -> WorkerGroupMessage {
        WorkerGroupMessage::PhaseSignal {
            worker_group_id: member,
            phase: phase.into(),
            signal: WorkerGroupPhaseSignal::Ready,
        }
    }

    #[test]
    fn pending_is_not_committed_and_exact_retries_never_enqueue_twice() {
        let receipts = PhaseReceipts::default();
        receipts.configure(2, ["profiling".into()]).unwrap();
        let (tx, mut rx) = mpsc::channel(1);
        assert_eq!(
            receipts.admit_with(
                signal(0, "profiling"),
                [1; 32],
                None,
                &tx,
                Inbound::scripted
            ),
            Disposition::Pending
        );
        assert_eq!(
            receipts.admit_with(
                signal(0, "profiling"),
                [1; 32],
                None,
                &tx,
                Inbound::scripted
            ),
            Disposition::Pending
        );
        assert_eq!(
            receipts.admit_with(
                signal(1, "profiling"),
                [2; 32],
                None,
                &tx,
                Inbound::scripted
            ),
            Disposition::Busy
        );
        rx.try_recv().unwrap().unwrap();
        assert!(rx.try_recv().is_err());
        receipts
            .finish(0, "profiling", WorkerGroupPhaseSignal::Ready, None, true)
            .unwrap();
        assert_eq!(
            receipts.admit_with(
                signal(0, "profiling"),
                [1; 32],
                None,
                &tx,
                Inbound::scripted
            ),
            Disposition::Committed
        );
        assert_eq!(
            receipts.admit_with(
                signal(0, "profiling"),
                [2; 32],
                None,
                &tx,
                Inbound::scripted
            ),
            Disposition::Rejected
        );
        assert_eq!(
            receipts.admit_with(
                signal(1, "profiling"),
                [2; 32],
                None,
                &tx,
                Inbound::scripted
            ),
            Disposition::Pending
        );
        receipts
            .finish(1, "profiling", WorkerGroupPhaseSignal::Ready, None, false)
            .unwrap();
        assert_eq!(
            receipts.admit_with(
                signal(1, "profiling"),
                [2; 32],
                None,
                &tx,
                Inbound::scripted
            ),
            Disposition::Rejected
        );
    }

    #[test]
    fn warmup_end_and_complete_have_independent_receipt_custody() {
        let receipts = PhaseReceipts::default();
        receipts.configure(1, ["warmup".into()]).unwrap();
        let (tx, mut rx) = mpsc::channel(2);
        for (index, signal) in [
            WorkerGroupPhaseSignal::WarmupEnd,
            WorkerGroupPhaseSignal::Complete,
        ]
        .into_iter()
        .enumerate()
        {
            let message = WorkerGroupMessage::PhaseSignal {
                worker_group_id: 0,
                phase: "warmup".into(),
                signal,
            };
            assert_eq!(
                receipts.admit_with(message, [index as u8; 32], None, &tx, Inbound::scripted),
                Disposition::Pending
            );
            receipts.finish(0, "warmup", signal, None, true).unwrap();
        }
        rx.try_recv().unwrap().unwrap();
        rx.try_recv().unwrap().unwrap();
    }

    #[test]
    fn unknown_identity_and_teardown_cannot_create_a_commit() {
        let receipts = PhaseReceipts::default();
        receipts.configure(1, ["profiling".into()]).unwrap();
        let (tx, _rx) = mpsc::channel(1);
        assert_eq!(
            receipts.admit_with(
                signal(1, "profiling"),
                [0; 32],
                None,
                &tx,
                Inbound::scripted
            ),
            Disposition::Rejected
        );
        assert_eq!(
            receipts.admit_with(signal(0, "unknown"), [0; 32], None, &tx, Inbound::scripted),
            Disposition::Rejected
        );
        assert_eq!(
            receipts.admit_with(
                signal(0, "profiling"),
                [0; 32],
                None,
                &tx,
                Inbound::scripted
            ),
            Disposition::Pending
        );
        receipts.stop();
        assert_eq!(
            receipts.admit_with(
                signal(0, "profiling"),
                [0; 32],
                None,
                &tx,
                Inbound::scripted
            ),
            Disposition::Stopped
        );
        assert!(
            receipts
                .finish(0, "profiling", WorkerGroupPhaseSignal::Ready, None, true)
                .is_err()
        );
    }
}
