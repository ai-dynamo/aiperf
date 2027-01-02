// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Capture-construction fixture that cannot accept any operation.

use aiperf_core::dispatch::turn::TurnToSend;
use anyhow::{Result, bail};
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;
use {
    aiperf_core::request_execution::dispatch::MeasuredContext,
    aiperf_core::request_execution::dispatch::MeasuredOutcome,
    aiperf_core::request_execution::dispatch::PreparedTurn,
    aiperf_core::request_execution::dispatch::RequestExecutor,
    aiperf_core::request_execution::dispatch::RequestReportDelivery,
};

pub struct InertExecutor;

#[async_trait(?Send)]
impl RequestExecutor for InertExecutor {
    fn set_run_origin(&self, _: i64) -> Result<()> {
        Ok(())
    }
    fn is_response_settled(&self, _: uuid::Uuid) -> bool {
        false
    }
    fn inference_dimensions(&self, _: &TurnToSend) -> aiperf_core::model::metrics::ModelEndpoint {
        Default::default()
    }
    fn configure_measurement(
        &self,
        _: aiperf_core::model::metrics::MetricsConfig,
        _: i64,
        _: tokio::sync::mpsc::UnboundedSender<RequestReportDelivery>,
    ) -> Result<()> {
        Ok(())
    }
    async fn execute_turn_measured_cancellable(
        &self,
        _: TurnToSend,
        _: &str,
        _: MeasuredContext,
        _: &dyn Fn(i64),
        _: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        bail!("capture fixture accepts no operations")
    }
    async fn execute_measured_cancellable(
        &self,
        _: PreparedTurn,
        _: MeasuredContext,
        _: &dyn Fn(i64),
        _: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        bail!("capture fixture accepts no operations")
    }
    async fn execute_measured_streaming_cancellable(
        &self,
        _: PreparedTurn,
        _: MeasuredContext,
        _: &dyn Fn(i64),
        _: &dyn aiperf_core::model::exchange::measure::TurnResponseObserver,
        _: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        bail!("capture fixture accepts no operations")
    }
    // Both barriers are genuinely empty: every execution method refuses before acceptance.
    async fn finish_reports(&self) -> Result<()> {
        Ok(())
    }
    async fn seal_reports(&self) -> Result<()> {
        Ok(())
    }
}

/// Capture fixture whose report seal stays pending until a test releases it.
///
/// Every other behavior delegates to [`InertExecutor`], including its `None`
/// credit transport, so a test can observe what the pump does before the
/// backend seal completes.
pub struct SealPendingExecutor {
    inner: InertExecutor,
    release: std::cell::RefCell<Option<tokio::sync::oneshot::Receiver<()>>>,
    reports: std::cell::RefCell<Option<tokio::sync::mpsc::UnboundedSender<RequestReportDelivery>>>,
}

impl SealPendingExecutor {
    pub fn new(release: tokio::sync::oneshot::Receiver<()>) -> Self {
        Self {
            inner: InertExecutor,
            release: std::cell::RefCell::new(Some(release)),
            reports: std::cell::RefCell::new(None),
        }
    }
}

#[async_trait(?Send)]
impl RequestExecutor for SealPendingExecutor {
    fn set_run_origin(&self, start_ns: i64) -> Result<()> {
        RequestExecutor::set_run_origin(&self.inner, start_ns)
    }
    fn is_response_settled(&self, uuid: uuid::Uuid) -> bool {
        RequestExecutor::is_response_settled(&self.inner, uuid)
    }
    fn inference_dimensions(
        &self,
        turn: &TurnToSend,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        RequestExecutor::inference_dimensions(&self.inner, turn)
    }
    fn configure_measurement(
        &self,
        config: aiperf_core::model::metrics::MetricsConfig,
        origin_ns: i64,
        reports: tokio::sync::mpsc::UnboundedSender<RequestReportDelivery>,
    ) -> Result<()> {
        // A real backend retains its report sender until execution teardown.
        // Keep a clone here so this fixture does not manufacture DeliveryClosed
        // before the pump's seal, independently of any credit transport fault.
        self.reports.borrow_mut().replace(reports.clone());
        RequestExecutor::configure_measurement(&self.inner, config, origin_ns, reports)
    }
    async fn execute_turn_measured_cancellable(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        RequestExecutor::execute_turn_measured_cancellable(
            &self.inner,
            turn,
            model,
            context,
            on_first_token,
            cancellation,
        )
        .await
    }
    async fn execute_measured_cancellable(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        RequestExecutor::execute_measured_cancellable(
            &self.inner,
            turn,
            context,
            on_first_token,
            cancellation,
        )
        .await
    }
    async fn execute_measured_streaming_cancellable(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        responses: &dyn aiperf_core::model::exchange::measure::TurnResponseObserver,
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        RequestExecutor::execute_measured_streaming_cancellable(
            &self.inner,
            turn,
            context,
            on_first_token,
            responses,
            cancellation,
        )
        .await
    }
    async fn finish_reports(&self) -> Result<()> {
        RequestExecutor::finish_reports(&self.inner).await
    }
    async fn seal_reports(&self) -> Result<()> {
        let release = self.release.borrow_mut().take();
        if let Some(release) = release {
            let _ = release.await;
        }
        RequestExecutor::seal_reports(&self.inner).await
    }
}
