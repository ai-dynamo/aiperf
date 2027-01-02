// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual placement readiness and portable width authority, without transport traffic.

use aiperf_core::clock::Clock;
use aiperf_core::clock::{RealClock, SimClock};
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::execution::{TraceCompletion, TracePlacement};
use aiperf_workloads::graph::placement::PreparedGraphAllocation;
use aiperf_workloads::graph::placement::{GraphPlacementError, TracePlacementFactory};
use async_trait::async_trait;
use std::rc::Rc;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use {
    aiperf_engine::graph::execution::GraphPlacementFactory,
    aiperf_engine::graph::execution::InlineGraphPlacementFactory,
    aiperf_engine::graph::execution::NativeRunnerGraphPlacementFactory,
};

struct Backend(Arc<AtomicUsize>);
impl Drop for Backend {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}
#[async_trait(?Send)]
impl TracePlacement for Backend {
    async fn execute_trace(
        &self,
        _: GraphTraceProgram,
        cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        Ok(TraceCompletion::Exhausted)
    }
    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}
struct Factory {
    ready: Arc<AtomicUsize>,
    dropped: Arc<AtomicUsize>,
    fail: Option<usize>,
}
impl TracePlacementFactory for Factory {
    fn create_backend(
        &self,
        id: usize,
        _: Option<Rc<dyn Clock>>,
    ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
        if self.fail == Some(id) {
            return Err(GraphPlacementError(
                "intentional preparation failure".into(),
            ));
        }
        self.ready.fetch_add(1, Ordering::SeqCst);
        Ok(Rc::new(Backend(self.dropped.clone())))
    }
}

#[test]
fn ready_roster_only_returns_after_all_backends_and_failed_startup_cleans_up() {
    let ready = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicUsize::new(0));
    let factory = |fail| {
        Arc::new(Factory {
            ready: ready.clone(),
            dropped: dropped.clone(),
            fail,
        })
    };
    // The thread-per-core factory refuses virtual clocks; inline placement
    // below retains the simulated-clock coverage.
    let prepared = NativeRunnerGraphPlacementFactory
        .build(2, factory(None), RealClock::new())
        .unwrap();
    assert_eq!(ready.load(Ordering::SeqCst), 2);
    assert_eq!(prepared.allocation.width(), 2);
    drop(prepared);
    assert_eq!(dropped.load(Ordering::SeqCst), 2);
    assert!(
        NativeRunnerGraphPlacementFactory
            .build(3, factory(Some(1)), RealClock::new())
            .is_err()
    );
    assert_eq!(ready.load(Ordering::SeqCst), 3);
    assert_eq!(dropped.load(Ordering::SeqCst), 3);
}

#[test]
fn inline_prepares_one_reactor_even_when_eight_were_requested() {
    let ready = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicUsize::new(0));
    let prepared = InlineGraphPlacementFactory
        .build(
            8,
            Arc::new(Factory {
                ready: ready.clone(),
                dropped: dropped.clone(),
                fail: None,
            }),
            Rc::new(SimClock::new()),
        )
        .unwrap();
    assert_eq!(prepared.allocation.width(), 1);
    assert_eq!(ready.load(Ordering::SeqCst), 1);
    drop(prepared);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}

#[test]
fn allocation_rejects_zero_and_nonportable_width() {
    assert!(PreparedGraphAllocation::new(0).is_err());
    if let Some(overflow) = (u32::MAX as usize).checked_add(1) {
        assert!(PreparedGraphAllocation::new(overflow).is_err());
    }
    assert!(serde_json::from_str::<PreparedGraphAllocation>("0").is_err());
    assert!(serde_json::from_str::<PreparedGraphAllocation>("4294967296").is_err());
    assert_eq!(
        serde_json::to_value(PreparedGraphAllocation::new(2).unwrap()).unwrap(),
        2
    );
}
