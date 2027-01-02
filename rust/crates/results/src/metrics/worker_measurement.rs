// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local concrete metric lifecycle, independent of request transport.

use crate::metrics::observer::NativeMetricsObserver;
use aiperf_core::clock::Clock;
use aiperf_core::model::metrics::{MetricsConfig, RecordIngest};
use anyhow::{Result, anyhow};
use std::{cell::RefCell, rc::Rc};
use uuid::Uuid;

/// A worker-local metric accumulator; the backend guards its lifecycle.
#[derive(Default)]
pub struct WorkerMeasurement {
    cell: RefCell<Option<Rc<NativeMetricsObserver>>>,
}

impl WorkerMeasurement {
    /// Install an observer for this worker's run before accepting operations.
    pub fn configure(&self, clock: Rc<dyn Clock>, config: MetricsConfig, origin_ns: i64) {
        *self.cell.borrow_mut() = Some(Rc::new(NativeMetricsObserver::new(
            clock, origin_ns, config,
        )));
    }

    /// Borrow the authority without transferring it into a report payload.
    pub fn observer(&self) -> Result<Rc<NativeMetricsObserver>> {
        self.cell
            .borrow()
            .clone()
            .ok_or_else(|| anyhow!("worker-local measurement was not configured before dispatch"))
    }

    /// Destructively extract after the owning backend's final sealed barrier.
    pub fn drain(&self, end_ns: i64) -> Vec<(Uuid, RecordIngest)> {
        match self.cell.borrow_mut().take() {
            Some(observer) => {
                observer
                    .take_finalizer_at(end_ns)
                    .finish_with_records()
                    .records
            }
            None => Vec::new(),
        }
    }
}
