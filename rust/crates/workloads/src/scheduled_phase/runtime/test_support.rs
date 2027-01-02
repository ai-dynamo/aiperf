// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Neutral test doubles for scheduled execution's injected report boundary.

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::observer::{CollectorObserver, ObserverTee};
use aiperf_core::model::exchange::dispatch::{
    ObservedRequestScalars, ReplayTerminalStatus, RequestObserver,
};
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::metrics::observer_metadata::{
    NativeReportFinalizer, NativeReportObserver, NativeReportObserverFactory,
    NativeResponseMetadata, ReportObserver,
};
use aiperf_core::model::metrics::{AccumulatorSummary, MetricsConfig, RecordIngest};
use uuid::Uuid;

use crate::scheduling::scheduled::{ScheduledRuntime, TurnDispatcher};
use crate::timing::{Phase, StopConfig};

pub struct NoopNativeReportObserver;

impl RequestObserver for NoopNativeReportObserver {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}

    fn on_admit(&self, _: Uuid, _: i64, _: usize) {}

    fn on_token(&self, _: Uuid, _: i64) {}

    fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {}

    fn record_response(&self, _: Uuid, _: NativeResponseMetadata) {}
}

impl ReportObserver for NoopNativeReportObserver {
    fn request_scalars(&self, _: Uuid) -> Option<ObservedRequestScalars> {
        None
    }

    fn record_error(&self, _: Uuid, _: ErrorDetails) {}

    fn snapshot_record(&self, _: Uuid, _: u64) -> Option<RecordIngest> {
        None
    }

    fn drain_terminal_record(&self, _: Uuid, _: u64) -> Option<RecordIngest> {
        None
    }
}

impl NativeReportObserver for NoopNativeReportObserver {
    fn take_finalizer_at(&self, _: i64) -> NativeReportFinalizer {
        Box::new(AccumulatorSummary::new)
    }
}

pub struct NoopNativeReportObserverFactory;

impl NativeReportObserverFactory for NoopNativeReportObserverFactory {
    fn create(
        &self,
        _: Rc<dyn Clock>,
        _: i64,
        _: MetricsConfig,
        _: bool,
    ) -> Rc<dyn NativeReportObserver> {
        Rc::new(NoopNativeReportObserver)
    }
}

static NOOP_NATIVE_RESULTS: NoopNativeReportObserverFactory = NoopNativeReportObserverFactory;

pub fn noop_native_results() -> &'static dyn NativeReportObserverFactory {
    &NOOP_NATIVE_RESULTS
}

pub struct TestMeasuredRuntime {
    pub runtime: Rc<ScheduledRuntime>,
    pub native_metrics: Rc<dyn NativeReportObserver>,
}

pub fn measured_runtime(
    clock: Rc<dyn Clock>,
    start_ns: i64,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: StopConfig,
    enforce_stop: bool,
    metrics: MetricsConfig,
    phase: Phase,
) -> TestMeasuredRuntime {
    let collector = Rc::new(CollectorObserver::new(true));
    let native_metrics = noop_native_results().create(clock.clone(), start_ns, metrics, true);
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
    TestMeasuredRuntime {
        runtime,
        native_metrics,
    }
}
