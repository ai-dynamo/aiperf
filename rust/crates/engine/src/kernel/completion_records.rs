// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reserved, nonblocking publication of actual completed request records.

use std::{cell::RefCell, collections::HashMap, rc::Rc};

use aiperf_results::records::writers::{
    CompletedRecordPermit, CompletedRecordSink, EvalRunRecordRow,
};
use anyhow::{Result, anyhow};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

pub struct PendingRecord {
    pub permit: Box<dyn CompletedRecordPermit>,
    pub ordinal: Option<usize>,
}

pub struct CompletionRecords {
    pub sink: Rc<dyn CompletedRecordSink>,
    pub pending: RefCell<HashMap<Uuid, PendingRecord>>,
}

impl CompletionRecords {
    pub fn new(sink: Rc<dyn CompletedRecordSink>) -> Self {
        Self {
            sink,
            pending: RefCell::new(HashMap::new()),
        }
    }

    /// Capacity waiting precedes measured execution and observes its cancellation.
    pub async fn reserve(&self, uuid: Uuid, cancellation: Option<&CancellationToken>) -> bool {
        let reservation = self.sink.reserve();
        let reserved = match cancellation {
            Some(cancellation) => tokio::select! {
                biased;
                _ = cancellation.cancelled() => return false,
                reserved = reservation => reserved,
            },
            None => reservation.await,
        };
        // The host lane owns sticky delivery failure. Do not reinterpret its
        // closure as a model/provider failure or replace the original outcome.
        let Ok(permit) = reserved else {
            return true;
        };
        let mut pending = self.pending.borrow_mut();
        match pending.entry(uuid) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(PendingRecord {
                    permit,
                    ordinal: None,
                });
            }
            std::collections::hash_map::Entry::Occupied(_) => {
                permit.publish(Err(anyhow!("duplicate completion-record reservation")));
            }
        }
        true
    }

    pub fn begun(&self, uuid: Uuid, ordinal: usize) {
        if let Some(pending) = self.pending.borrow_mut().get_mut(&uuid) {
            pending.ordinal = Some(ordinal);
        }
    }

    /// Discard owns no completed row, including when terminal observation follows.
    pub fn discard(&self, uuid: Uuid) {
        self.pending.borrow_mut().remove(&uuid);
    }

    pub fn clear(&self) {
        self.pending.borrow_mut().clear();
    }

    pub fn publish(
        &self,
        uuid: Uuid,
        project: impl FnOnce(usize) -> Option<Result<EvalRunRecordRow>>,
    ) {
        let pending = self.pending.borrow_mut().remove(&uuid);
        let Some(pending) = pending else {
            return;
        };
        let Some(ordinal) = pending.ordinal else {
            pending.permit.publish(Err(anyhow!(
                "completed record has no measured dispatch identity"
            )));
            return;
        };
        if let Some(row) = project(ordinal) {
            // Commit before yielding. A later cancellation cannot retract a
            // queued physical completion; final drain/flush gates publication.
            pending.permit.publish(row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::metrics::captured::{CapturedModelOutput, CapturedRecord};
    use aiperf_results::records::writers::RecordReservation;
    use std::sync::Arc;
    use tokio::sync::{OwnedSemaphorePermit, Semaphore};

    struct Sink {
        capacity: Arc<Semaphore>,
        rows: Rc<RefCell<Vec<Result<EvalRunRecordRow>>>>,
    }

    struct Permit {
        _capacity: OwnedSemaphorePermit,
        rows: Rc<RefCell<Vec<Result<EvalRunRecordRow>>>>,
    }

    impl CompletedRecordPermit for Permit {
        fn publish(self: Box<Self>, row: Result<EvalRunRecordRow>) {
            self.rows.borrow_mut().push(row);
        }
    }

    impl CompletedRecordSink for Sink {
        fn reserve(&self) -> RecordReservation<'_> {
            Box::pin(async move {
                let capacity = self.capacity.clone().acquire_owned().await?;
                Ok(Box::new(Permit {
                    _capacity: capacity,
                    rows: self.rows.clone(),
                }) as Box<dyn CompletedRecordPermit>)
            })
        }
    }

    fn row() -> EvalRunRecordRow {
        EvalRunRecordRow::from_eval_node(&CapturedRecord {
            uuid: Uuid::from_u128(1),
            x_correlation_id: "fixture".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: aiperf_core::model::metrics::RecordIngest::minimal(
                1,
                2,
                aiperf_core::model::metrics::Phase::Profiling,
            ),
        })
    }

    #[tokio::test]
    async fn reservation_wait_observes_cancellation_and_releases_capacity() {
        let sink = Rc::new(Sink {
            capacity: Arc::new(Semaphore::new(1)),
            rows: Rc::new(RefCell::new(Vec::new())),
        });
        let completion = CompletionRecords::new(sink.clone());
        let first = Uuid::from_u128(1);
        let second = Uuid::from_u128(2);
        assert!(completion.reserve(first, None).await);
        let cancellation = CancellationToken::new();
        let waiting = completion.reserve(second, Some(&cancellation));
        tokio::pin!(waiting);
        tokio::select! {
            biased;
            _ = &mut waiting => panic!("capacity-one reservation must wait"),
            _ = tokio::task::yield_now() => {},
        }
        cancellation.cancel();
        assert!(!waiting.await);
        assert_eq!(completion.pending.borrow().len(), 1);
        assert!(sink.rows.borrow().is_empty());
        completion.discard(first);
        assert_eq!(sink.capacity.available_permits(), 1);
    }

    #[tokio::test]
    async fn synchronous_commit_is_once_only_and_discard_never_emits() {
        let sink = Rc::new(Sink {
            capacity: Arc::new(Semaphore::new(1)),
            rows: Rc::new(RefCell::new(Vec::new())),
        });
        let completion = CompletionRecords::new(sink.clone());
        let uuid = Uuid::from_u128(1);
        assert!(completion.reserve(uuid, None).await);
        completion.begun(uuid, 17);
        completion.publish(uuid, |ordinal| {
            assert_eq!(ordinal, 17);
            Some(Ok(row()))
        });
        completion.publish(uuid, |_| panic!("completed snapshot must not repeat"));
        assert_eq!(sink.rows.borrow().len(), 1);
        assert_eq!(sink.capacity.available_permits(), 1);
        assert!(completion.reserve(uuid, None).await);
        completion.begun(uuid, 18);
        completion.discard(uuid);
        completion.publish(uuid, |_| panic!("discarded turn must not project"));
        assert_eq!(sink.rows.borrow().len(), 1);
        assert_eq!(sink.capacity.available_permits(), 1);
    }

    #[tokio::test]
    async fn missing_measurement_releases_reservation_and_projection_fault_is_delivered() {
        let sink = Rc::new(Sink {
            capacity: Arc::new(Semaphore::new(1)),
            rows: Rc::new(RefCell::new(Vec::new())),
        });
        let completion = CompletionRecords::new(sink.clone());
        let uuid = Uuid::from_u128(1);
        assert!(completion.reserve(uuid, None).await);
        completion.begun(uuid, 0);
        completion.publish(uuid, |_| None);
        assert!(sink.rows.borrow().is_empty());
        assert_eq!(sink.capacity.available_permits(), 1);
        assert!(completion.reserve(uuid, None).await);
        completion.begun(uuid, 1);
        completion.publish(uuid, |_| Some(Err(anyhow!("fixture projection failure"))));
        assert_eq!(sink.rows.borrow().len(), 1);
        assert!(sink.rows.borrow()[0].is_err());
        assert_eq!(sink.capacity.available_permits(), 1);
    }
}
