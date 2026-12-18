// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Logical payload diagnostics for the record-processor intake.
//!
//! The intake itself accepts without blocking, but the execution worker that
//! produces into it pauses admission at its own report-tail budget
//! (`crate::request::turn_execution::REPORT_TAIL_BUDGET_BYTES`), which
//! counts a report from freeze until this processor acknowledges it. These
//! counters are therefore early-warning diagnostics, not the bound itself.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const WARN_BYTES: usize = 64 * 1024 * 1024;
const REARM_BYTES: usize = 32 * 1024 * 1024;
const WARNED: usize = 1usize << (usize::BITS - 1);

/// Bytes and warning state share one atomic so a concurrent release cannot
/// rearm a warning after another producer has already crossed the threshold.
#[derive(Default)]
pub(super) struct Backlog {
    state: AtomicUsize,
    high_water_bytes: AtomicUsize,
}

impl Backlog {
    fn add(&self, bytes: usize) -> Option<bool> {
        let mut state = self.state.load(Ordering::Relaxed);
        loop {
            let pending = (state & !WARNED).checked_add(bytes)?;
            if pending & WARNED != 0 {
                return None;
            }
            let warns = pending >= WARN_BYTES && state & WARNED == 0;
            let next = pending | if warns { WARNED } else { state & WARNED };
            match self.state.compare_exchange_weak(
                state,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.high_water_bytes.fetch_max(pending, Ordering::Relaxed);
                    return Some(warns);
                }
                Err(actual) => state = actual,
            }
        }
    }

    fn release(&self, bytes: usize) {
        let mut state = self.state.load(Ordering::Relaxed);
        loop {
            let pending = (state & !WARNED) - bytes;
            let next = pending
                | if pending < REARM_BYTES {
                    0
                } else {
                    state & WARNED
                };
            match self.state.compare_exchange_weak(
                state,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => state = actual,
            }
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.state.load(Ordering::Relaxed) & !WARNED
    }

    pub(super) fn high_water_bytes(&self) -> usize {
        self.high_water_bytes.load(Ordering::Relaxed)
    }
}

/// Admission charges both views before publication. The envelope retains the
/// charge through processing; failed sends, receiver loss and unwinding release it.
pub(super) struct PayloadCharge {
    worker: Arc<Backlog>,
    total: Arc<Backlog>,
    bytes: usize,
}

impl PayloadCharge {
    pub(super) fn new(
        worker: Arc<Backlog>,
        total: Arc<Backlog>,
        name: &str,
        bytes: usize,
    ) -> Option<Self> {
        let worker_warns = worker.add(bytes)?;
        let Some(total_warns) = total.add(bytes) else {
            worker.release(bytes);
            return None;
        };
        if worker_warns {
            tracing::warn!(
                processor = name,
                retained_payload_bytes = worker.bytes(),
                run_retained_payload_bytes = total.bytes(),
                "record processor intake exceeded 64 MiB; its payload counter is distinct from \
                 the worker report-tail admission counter"
            );
        }
        if total_warns {
            tracing::warn!(
                retained_payload_bytes = total.bytes(),
                "aggregate record processor intake exceeded 64 MiB; individual worker report-tail \
                 admission thresholds are independent of this aggregate"
            );
        }
        Some(Self {
            worker,
            total,
            bytes,
        })
    }
}

impl Drop for PayloadCharge {
    fn drop(&mut self) {
        self.worker.release(self.bytes);
        self.total.release(self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warning_rearms_only_below_low_water_mark() {
        let backlog = Backlog::default();
        assert_eq!(backlog.add(WARN_BYTES), Some(true));
        assert_eq!(backlog.add(1), Some(false));
        backlog.release(WARN_BYTES + 1 - REARM_BYTES);
        assert_eq!(backlog.add(WARN_BYTES - REARM_BYTES), Some(false));
        backlog.release(WARN_BYTES - REARM_BYTES + 1);
        assert_eq!(backlog.add(WARN_BYTES - REARM_BYTES + 1), Some(true));
        backlog.release(WARN_BYTES);
        assert_eq!(backlog.bytes(), 0);
    }

    #[test]
    fn aggregate_counts_multiple_processors_and_releases_every_charge() {
        let first = Arc::new(Backlog::default());
        let second = Arc::new(Backlog::default());
        let total = Arc::new(Backlog::default());
        let a = PayloadCharge::new(first.clone(), total.clone(), "first", REARM_BYTES).unwrap();
        let b = PayloadCharge::new(second.clone(), total.clone(), "second", REARM_BYTES).unwrap();
        assert_eq!(first.bytes(), REARM_BYTES);
        assert_eq!(second.bytes(), REARM_BYTES);
        assert_eq!(total.bytes(), WARN_BYTES);
        assert_eq!(first.state.load(Ordering::Relaxed) & WARNED, 0);
        assert_ne!(total.state.load(Ordering::Relaxed) & WARNED, 0);
        drop(a);
        assert_eq!(total.bytes(), REARM_BYTES);
        drop(b);
        assert_eq!(total.bytes(), 0);
        assert_eq!(first.high_water_bytes(), REARM_BYTES);
        assert_eq!(second.high_water_bytes(), REARM_BYTES);
        assert_eq!(total.high_water_bytes(), WARN_BYTES);
        assert_eq!(total.state.load(Ordering::Relaxed) & WARNED, 0);
    }

    #[test]
    fn intake_charges_payload_and_receiver_loss_releases_it() {
        use {
            crate::capture::execute::capture_service::processors::ProcessorInput,
            crate::capture::execute::capture_service::processors::ProcessorSender,
        };
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        let worker = Arc::new(Backlog::default());
        let total = Arc::new(Backlog::default());
        let sender = ProcessorSender {
            sender,
            backlog: worker.clone(),
            total: total.clone(),
            name: Arc::from("test-records"),
        };
        let record = aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        );
        sender
            .send(ProcessorInput::Retained(vec![(uuid::Uuid::nil(), record)]))
            .ok()
            .unwrap();
        assert!(worker.bytes() >= std::mem::size_of::<aiperf_core::model::metrics::RecordIngest>());
        assert_eq!(worker.bytes(), total.bytes());
        drop(receiver);
        assert_eq!(worker.bytes(), 0);
        assert_eq!(total.bytes(), 0);
        let record = aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        );
        assert!(
            sender
                .send(ProcessorInput::Retained(vec![(uuid::Uuid::nil(), record)]))
                .is_err()
        );
        assert_eq!(worker.bytes(), 0);
        assert_eq!(total.bytes(), 0);
    }

    #[test]
    fn failed_aggregate_admission_rolls_back_worker_bytes() {
        let worker = Arc::new(Backlog::default());
        let total = Arc::new(Backlog::default());
        assert_eq!(total.add(WARNED - 1), Some(true));
        assert!(PayloadCharge::new(worker.clone(), total.clone(), "worker", 1).is_none());
        assert_eq!(worker.bytes(), 0);
        assert_eq!(total.bytes(), WARNED - 1);
    }
}
