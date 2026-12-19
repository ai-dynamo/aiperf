// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-side native-metrics measurement for scheduled runtimes.
//!
//! The scheduling runtime records into the observers it is handed and never
//! builds a results-side observer. This module composes the native metrics
//! observer into a runtime and finalizes its summary into the run report once
//! the runtime has drained.

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::observer::{CollectorObserver, ObserverTee};
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::timing::{Phase, StopConfig};

use aiperf_workloads::scheduling::scheduled::{ScheduledRuntime, TurnDispatcher};

/// A scheduled runtime measured by a native metrics observer.
#[derive(Clone)]
pub struct NativeMeasuredRuntime {
    /// The scheduled runtime.
    pub runtime: Rc<ScheduledRuntime>,
    /// The runtime's measurement sink, finalized by the workload-owned native finalizer.
    pub native_metrics: Rc<NativeMetricsObserver>,
}

/// Build a runtime whose events fan out to a performance collector and a
/// native metrics observer configured by `metrics`, the observer also being
/// the runtime's measurement sink.
pub fn native_measured_runtime(
    clock: Rc<dyn Clock>,
    start_ns: i64,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: StopConfig,
    enforce_stop: bool,
    metrics: MetricsConfig,
    phase: Phase,
) -> NativeMeasuredRuntime {
    let collector = Rc::new(CollectorObserver::new(true));
    let native_metrics = Rc::new(NativeMetricsObserver::new(clock.clone(), start_ns, metrics));
    let observer: Rc<dyn RequestObserver> = Rc::new(ObserverTee::new(vec![
        collector.clone(),
        native_metrics.clone(),
    ]));
    let runtime = ScheduledRuntime::new(
        clock,
        start_ns,
        dispatcher,
        stop,
        enforce_stop,
        collector,
        native_metrics.clone(),
        observer,
        None,
        phase,
    );
    NativeMeasuredRuntime {
        runtime,
        native_metrics,
    }
}

/// [`native_measured_runtime`] with the default metrics policy, for callers
/// that never read the native summary but keep its request-settlement view.
pub fn native_scheduled_runtime(
    clock: Rc<dyn Clock>,
    start_ns: i64,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: StopConfig,
    enforce_stop: bool,
    phase: Phase,
) -> Rc<ScheduledRuntime> {
    native_measured_runtime(
        clock,
        start_ns,
        dispatcher,
        stop,
        enforce_stop,
        MetricsConfig::default(),
        phase,
    )
    .runtime
}
