// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real co-located HTTP execution and per-turn report settlement for SSE benches.
//!
//! These sequential benches retain the complete native rows, but transfer each
//! row and acknowledge its genuine report before completing the timed dispatch.
//! Final sealing therefore has no count, row-transfer or delivery backlog.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::endpoints::PreparedEndpointTable;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use aiperf_core::model::metrics::{MetricsConfig, ModelEndpoint, RecordIngest};
use aiperf_core::request_execution::dispatch::{
    CountReceipt, IngestDemand, IngestReceipt, OperationControlPolicy, PayloadReceipt,
    ReportDemand, RequestReportDelivery, RequestReportError,
};
use aiperf_core::request_execution::{MeasuredContext, RequestExecutor};
use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
use {
    aiperf_core::endpoints::PreparedEndpointTableFactory,
    aiperf_engine::request::turn_execution::ExecutionBackendConfig,
    aiperf_engine::request::turn_execution::ExecutionTransportPolicy,
    aiperf_engine::request::turn_execution::HttpExecutionFactory,
    aiperf_engine::request::turn_execution::RequestExecutorFactory,
};

struct ChatTable(fn() -> PreparedEndpointTable);

impl PreparedEndpointTableFactory for ChatTable {
    fn prepare_worker(&self) -> Result<PreparedEndpointTable> {
        Ok((self.0)())
    }
}

/// Sequential scheduled dispatcher over the product's one-worker HTTP backend.
pub struct ScheduledHttp {
    backend: Rc<dyn RequestExecutor>,
    clock: Rc<dyn Clock>,
    origin_ns: i64,
    reports: RefCell<Option<mpsc::UnboundedReceiver<RequestReportDelivery>>>,
    records: RefCell<Vec<RecordIngest>>,
}

impl ScheduledHttp {
    /// Build the actual co-located placement without exposing its private type.
    pub fn new(
        clock: Rc<dyn Clock>,
        base_url: &str,
        prepare_endpoints: fn() -> PreparedEndpointTable,
    ) -> Rc<Self> {
        let origin_ns = clock.now_ns();
        let backend = HttpExecutionFactory
            .build(ExecutionBackendConfig {
                workers: 1,
                coordinator_clock: clock.clone(),
                real_clock_anchor: RealClockAnchor::now(),
                base_urls: vec![base_url.to_owned()],
                model: "bench-model".into(),
                transport: ExecutionTransportPolicy::default(),
                prepared_endpoints: Some(Arc::new(ChatTable(prepare_endpoints))),
                credit_materializer: None,
                worker_labels: None,
                virtual_worker_width: None,
                token_accounting: None,
                content_server_base: None,
            })
            .expect("real co-located HTTP backend");
        let (sender, receiver) = mpsc::unbounded_channel();
        backend
            .configure_measurement(MetricsConfig::default(), origin_ns, sender)
            .expect("configure native report delivery");
        Rc::new(Self {
            backend,
            clock,
            origin_ns,
            reports: RefCell::new(Some(receiver)),
            records: RefCell::new(Vec::new()),
        })
    }

    /// Prove timed completion has already reconciled every expected report.
    pub fn assert_settled(&self, turns: usize) {
        assert_eq!(self.records.borrow().len(), turns, "one real row per turn");
        assert!(matches!(
            self.reports
                .borrow_mut()
                .as_mut()
                .expect("no dispatch is pending")
                .try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
    }

    /// Seal the empty final cohort and join transport resources outside timing.
    pub async fn shutdown(&self, turns: usize) {
        self.assert_settled(turns);
        self.backend
            .seal_reports()
            .await
            .expect("seal reconciled reports");
        assert!(
            self.backend
                .drain_records(self.clock.now_ns())
                .expect("sealed native observer extraction")
                .is_empty(),
            "every row must have transferred inside its timed dispatch"
        );
        self.assert_settled(turns);
        self.backend.shutdown().await.expect("join HTTP backend");
    }

    async fn dispatch(
        &self,
        turn: TurnToSend,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<TurnDispatchOutcome> {
        let uuid = turn.uuid;
        let context = MeasuredContext {
            credit_phase: turn.credit_phase,
            arrival_ns: self.clock.now_ns().saturating_sub(self.origin_ns),
            input_length: turn.input_length,
            requested_output_length: turn.max_output_tokens,
            metadata: RequestMetricMetadata {
                turn_index: u32::try_from(turn.turn_index)?,
                client_input_tokens: Some(turn.input_tokens),
                conversation_id: Some(turn.conversation_id.clone()),
                requested_output_tokens_authored: turn.max_output_tokens_authored,
                dimensions: self.backend.inference_dimensions(&turn),
                ..RequestMetricMetadata::default()
            },
            report: ReportDemand {
                ingest: IngestDemand::Consume,
                raw_exchange: false,
                response_capture: false,
            },
            control_policy: OperationControlPolicy {
                context_overflow_substrings: Arc::from([]),
                classify_context_overflow:
                    aiperf_workloads::agentx::scenario::is_context_overflow_response,
            },
        };
        let mut receiver = self
            .reports
            .borrow_mut()
            .take()
            .context("sequential bench dispatch")?;
        let result = async {
            let measured = self
                .backend
                .execute_turn_measured_cancellable(
                    turn,
                    "bench-model",
                    context,
                    first,
                    cancellation,
                )
                .await?;
            ensure!(measured.uuid == uuid, "operation identity mismatch");
            let delivery = receiver
                .recv()
                .await
                .context("accepted turn report delivery")?;
            let accepted: Result<_> = (|| {
                let ready = delivery.result?;
                ensure!(
                    delivery.uuid == uuid && ready.uuid == uuid,
                    "report identity mismatch"
                );
                ensure!(
                    ready.settlement == measured.settlement && ready.control == measured.control,
                    "report must preserve original operation facts"
                );
                ensure!(
                    ready.receipt.uuid == uuid
                        && ready.receipt.ingest == IngestReceipt::Consumed
                        && ready.receipt.counts == CountReceipt::NotRequested
                        && ready.receipt.raw_exchange == PayloadReceipt::NotRequested
                        && ready.receipt.response_capture == PayloadReceipt::NotRequested,
                    "report obligations must match the original uncounted HTTP fixture"
                );
                ensure!(
                    ready.exchange.is_none() && ready.response.is_none(),
                    "no unrequested payload"
                );
                let ingest = ready.ingest.context("complete authoritative native row")?;
                ensure!(
                    !ingest.errored && !ingest.canceled,
                    "measured report must succeed"
                );
                self.records.borrow_mut().push(ingest);
                Ok(ready.receipt)
            })();
            match accepted {
                Ok(receipt) => delivery
                    .accepted
                    .send(Ok(receipt))
                    .map_err(|_| anyhow::anyhow!("report acknowledgement closed"))?,
                Err(error) => {
                    let _ = delivery
                        .accepted
                        .send(Err(RequestReportError::InvalidLifecycle));
                    return Err(error);
                }
            }
            self.backend.finish_reports().await?;
            ensure!(
                matches!(receiver.try_recv(), Err(mpsc::error::TryRecvError::Empty)),
                "one accepted operation must deliver exactly one report"
            );
            let mut outcome = measured.result?.outcome;
            outcome.model_response.context_overflow = measured.control.context_overflow;
            Ok(outcome)
        }
        .await;
        *self.reports.borrow_mut() = Some(receiver);
        result
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for ScheduledHttp {
    fn close_session(&self, session_id: &str) {
        self.backend.close_session(session_id);
    }

    fn inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint {
        self.backend.inference_dimensions(turn)
    }

    async fn finish_reports(&self) -> Result<()> {
        self.backend.finish_reports().await
    }

    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        first: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        self.dispatch(turn, first, CancellationToken::new()).await
    }

    async fn dispatch_turn_cancellable(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        self.dispatch(turn, first, cancellation).await.map(Some)
    }
}
