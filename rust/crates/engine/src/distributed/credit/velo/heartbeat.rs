// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One pending liveness update per planned worker group, not per active credit.
//!
//! Only Heartbeat is replaceable: first-token, terminal, adaptive and graph
//! events must keep their lossless lane. These slots bound stored heartbeats,
//! not Velo's dispatcher tasks or the rest of the control plane.

use parking_lot::Mutex;
use tokio::sync::Notify;

use crate::distributed::credit::protocol::{WorkerGroupCreditEvent, WorkerGroupCreditFrame};

pub(super) struct LatestHeartbeats {
    pending: Mutex<Pending>,
    changed: Notify,
}

struct Pending {
    slots: Box<[Option<WorkerGroupCreditFrame>]>,
    cursor: usize,
    is_closed: bool,
}

impl LatestHeartbeats {
    pub(super) fn new(groups: usize) -> Self {
        Self {
            pending: Mutex::new(Pending {
                slots: vec![None; groups].into_boxed_slice(),
                cursor: 0,
                is_closed: false,
            }),
            changed: Notify::new(),
        }
    }

    pub(super) fn store(&self, frame: WorkerGroupCreditFrame) -> bool {
        // The caller validates the entire batch and admitted member first.
        // Refuse other variants defensively: none may enter a replaceable slot.
        if !matches!(frame.event, WorkerGroupCreditEvent::Heartbeat(_)) {
            return false;
        }
        let mut pending = self.pending.lock();
        if pending.is_closed {
            return false;
        }
        let Some(slot) = pending.slots.get_mut(frame.worker_group_id as usize) else {
            return false;
        };
        if slot
            .as_ref()
            .is_some_and(|old| old.sequence >= frame.sequence)
        {
            return true;
        }
        *slot = Some(frame);
        drop(pending);
        self.changed.notify_one();
        true
    }

    pub(super) fn take(&self) -> Option<WorkerGroupCreditFrame> {
        let mut pending = self.pending.lock();
        let count = pending.slots.len();
        for offset in 0..count {
            let index = (pending.cursor + offset) % count;
            if let Some(frame) = pending.slots[index].take() {
                pending.cursor = (index + 1) % count;
                return Some(frame);
            }
        }
        None
    }

    pub(super) fn take_snapshot(&self) -> Vec<WorkerGroupCreditFrame> {
        let mut pending = self.pending.lock();
        let count = pending.slots.len();
        let mut frames = Vec::new();
        for offset in 0..count {
            let index = (pending.cursor + offset) % count;
            if let Some(frame) = pending.slots[index].take() {
                frames.push(frame);
            }
        }
        frames
    }

    pub(super) fn close(&self) {
        let mut pending = self.pending.lock();
        if !pending.is_closed {
            pending.is_closed = true;
            pending.slots.fill(None);
        }
    }

    pub(super) async fn changed(&self) {
        self.changed.notified().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::credit::protocol::worker_group_worker_id;
    use aiperf_workloads::routing::events::CreditHeartbeatEvent;
    use aiperf_workloads::routing::ids::{CreditId, Tick};

    fn heartbeat(group: u32, sequence: u64) -> WorkerGroupCreditFrame {
        WorkerGroupCreditFrame::new(
            group,
            sequence,
            WorkerGroupCreditEvent::Heartbeat(CreditHeartbeatEvent {
                worker: worker_group_worker_id(group),
                credit: CreditId(sequence),
                at: Tick(sequence),
            }),
        )
    }

    #[test]
    fn a_flood_retains_one_latest_update_per_member_and_no_terminals() {
        let latest = LatestHeartbeats::new(8);
        for sequence in 0..100_000 {
            latest.store(heartbeat((sequence % 8) as u32, sequence));
        }
        assert_eq!(latest.pending.lock().slots.iter().flatten().count(), 8);
        for group in 0..8 {
            let frame = latest.take().unwrap();
            assert_eq!(frame.worker_group_id, group);
            assert_eq!(frame.sequence, 99_992 + u64::from(group));
        }
        assert!(latest.take().is_none());
        latest.store(WorkerGroupCreditFrame::new(
            0,
            100_001,
            WorkerGroupCreditEvent::GraphWindowFlushed {
                worker: worker_group_worker_id(0),
                phase: 0,
                at: Tick(1),
            },
        ));
        assert!(latest.take().is_none());
    }

    #[test]
    fn a_late_older_update_cannot_replace_a_newer_pending_one() {
        let latest = LatestHeartbeats::new(1);
        latest.store(heartbeat(0, 7));
        latest.store(heartbeat(0, 6));
        assert_eq!(latest.take().unwrap().sequence, 7);
        assert!(LatestHeartbeats::new(0).take().is_none());
    }
}
