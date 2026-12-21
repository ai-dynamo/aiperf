// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static-versus-erased cost at the thread-per-core request boundary.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use criterion::{BatchSize, Criterion, black_box, criterion_group, criterion_main};
use uuid::Uuid;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::TurnResponseObserver;
use aiperf_core::model::metrics::ModelEndpoint;
use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_core::request_execution::dispatch::{
    IngestDemand, OperationControlPolicy, PendingRequestReport, ReportDemand,
};
use aiperf_core::request_execution::{
    DispatchResult, Dispatcher, MeasuredContext, MeasuredOutcome, PreparedEndpointBinding,
    PreparedTurn, Request, RequestExecutor,
};
use aiperf_engine::request::turn_execution::WorkerSink;

struct NoopObserver;

impl RequestObserver for NoopObserver {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}

    fn on_admit(&self, _: Uuid, _: i64, _: usize) {}

    fn on_token(&self, _: Uuid, _: i64) {}

    fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {}
}

struct NoopSink {
    clock: Rc<dyn Clock>,
}

#[async_trait(?Send)]
impl WorkerSink for NoopSink {
    fn set_run_origin(&self, _: i64) {}

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(&self, _: &aiperf_core::dispatch::turn::TurnToSend) -> ModelEndpoint {
        ModelEndpoint::default()
    }

    fn supports_response_streaming(&self) -> bool {
        true
    }
}

#[async_trait(?Send)]
impl Dispatcher for NoopSink {
    fn inference_dimensions(&self, _: &Request) -> ModelEndpoint {
        ModelEndpoint::default()
    }

    fn supports_response_streaming(&self) -> bool {
        true
    }

    async fn dispatch_collect(
        &self,
        _: PreparedTurn,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
        _: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        unreachable!("criterion drops the constructed dispatch future without polling it")
    }

    async fn dispatch_collect_streaming(
        &self,
        _: PreparedTurn,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
        _: Option<&dyn TurnResponseObserver>,
        _: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        unreachable!("criterion drops the constructed dispatch future without polling it")
    }
}

#[async_trait(?Send)]
impl RequestExecutor for NoopSink {
    fn is_response_settled(&self, _uuid: uuid::Uuid) -> bool {
        // This test or benchmark executor performs no asynchronous response accounting.
        false
    }

    fn set_run_origin(&self, _: i64) -> Result<()> {
        Ok(())
    }

    fn inference_dimensions(&self, _: &aiperf_core::dispatch::turn::TurnToSend) -> ModelEndpoint {
        ModelEndpoint::default()
    }

    async fn execute_measured(
        &self,
        _: PreparedTurn,
        _: MeasuredContext,
        _: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        unreachable!("criterion drops the constructed execution future without polling it")
    }

    async fn execute_turn_measured_cancellable(
        &self,
        _: aiperf_core::dispatch::turn::TurnToSend,
        _: &str,
        _: MeasuredContext,
        _: &dyn Fn(i64),
        _: tokio_util::sync::CancellationToken,
    ) -> Result<MeasuredOutcome> {
        unreachable!("criterion drops the constructed execution future without polling it")
    }

    async fn execute_measured_cancellable(
        &self,
        _: PreparedTurn,
        _: MeasuredContext,
        _: &dyn Fn(i64),
        _: tokio_util::sync::CancellationToken,
    ) -> Result<MeasuredOutcome> {
        unreachable!("criterion drops the constructed execution future without polling it")
    }

    async fn execute_measured_streaming_cancellable(
        &self,
        _: PreparedTurn,
        _: MeasuredContext,
        _: &dyn Fn(i64),
        _: &dyn TurnResponseObserver,
        _: tokio_util::sync::CancellationToken,
    ) -> Result<MeasuredOutcome> {
        unreachable!("criterion drops the constructed execution future without polling it")
    }

    async fn finish_reports(&self) -> Result<()> {
        unreachable!("construction-only benchmark never runs report barriers")
    }

    async fn seal_reports(&self) -> Result<()> {
        unreachable!("construction-only benchmark never runs report barriers")
    }
}

fn prepared_turn() -> PreparedTurn {
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "criterion-session".to_owned(),
        responses_continuation_keys: None,
        request: Request {
            uuid: Uuid::nil(),
            input_length: 1,
            max_output_tokens: 1,
            prompt_text: None,
            body: None,
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: false,
            x_correlation_id: Some("criterion-session".to_owned()),
            is_final_turn: true,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "criterion-model".to_owned(),
        endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").expect("valid endpoint id"),
        }),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

fn measured_context() -> MeasuredContext {
    MeasuredContext {
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        arrival_ns: 0,
        input_length: 1,
        requested_output_length: 1,
        metadata: RequestMetricMetadata::default(),
        report: ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange: false,
            response_capture: false,
        },
        control_policy: OperationControlPolicy {
            context_overflow_substrings: Arc::from([]),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        },
    }
}

fn bench_dispatch_boundary(criterion: &mut Criterion) {
    let sink = NoopSink {
        clock: RealClock::new(),
    };
    let erased_worker: &dyn WorkerSink = black_box(&sink);
    let erased_executor: &dyn RequestExecutor = black_box(&sink);
    let observer = NoopObserver;
    let on_first_token = |_: i64| {};

    let mut worker = criterion.benchmark_group("worker_sink_dispatch_future");
    worker.bench_function("static", |bencher| {
        bencher.iter_batched(
            || {
                let context = measured_context();
                (
                    prepared_turn(),
                    PendingRequestReport::new(Uuid::nil(), context.report, context.control_policy),
                )
            },
            |(turn, mut report)| {
                drop(black_box(Dispatcher::dispatch_collect_streaming(
                    black_box(&sink),
                    turn,
                    black_box(&observer),
                    black_box(&on_first_token),
                    None,
                    black_box(&mut report),
                )));
            },
            BatchSize::SmallInput,
        );
    });
    worker.bench_function("erased", |bencher| {
        bencher.iter_batched(
            || {
                let context = measured_context();
                (
                    prepared_turn(),
                    PendingRequestReport::new(Uuid::nil(), context.report, context.control_policy),
                )
            },
            |(turn, mut report)| {
                drop(black_box(Dispatcher::dispatch_collect_streaming(
                    erased_worker,
                    turn,
                    black_box(&observer),
                    black_box(&on_first_token),
                    None,
                    black_box(&mut report),
                )));
            },
            BatchSize::SmallInput,
        );
    });
    worker.finish();

    let mut executor = criterion.benchmark_group("request_executor_future");
    executor.bench_function("static", |bencher| {
        bencher.iter_batched(
            || (prepared_turn(), measured_context()),
            |(turn, context)| {
                drop(black_box(RequestExecutor::execute_measured(
                    black_box(&sink),
                    turn,
                    context,
                    black_box(&on_first_token),
                )));
            },
            BatchSize::SmallInput,
        );
    });
    executor.bench_function("erased", |bencher| {
        bencher.iter_batched(
            || (prepared_turn(), measured_context()),
            |(turn, context)| {
                drop(black_box(RequestExecutor::execute_measured(
                    erased_executor,
                    turn,
                    context,
                    black_box(&on_first_token),
                )));
            },
            BatchSize::SmallInput,
        );
    });
    executor.finish();

    // Same future construction as above, preceded by the default `close_session`
    // call, to isolate the per-session boundary cost.
    let mut session = criterion.benchmark_group("request_executor_session_boundary");
    session.bench_function("static", |bencher| {
        bencher.iter_batched(
            || (prepared_turn(), measured_context()),
            |(turn, context)| {
                RequestExecutor::close_session(black_box(&sink), black_box("criterion-session"));
                drop(black_box(RequestExecutor::execute_measured(
                    black_box(&sink),
                    turn,
                    context,
                    black_box(&on_first_token),
                )));
            },
            BatchSize::SmallInput,
        );
    });
    session.bench_function("erased", |bencher| {
        bencher.iter_batched(
            || (prepared_turn(), measured_context()),
            |(turn, context)| {
                erased_executor.close_session(black_box("criterion-session"));
                drop(black_box(RequestExecutor::execute_measured(
                    erased_executor,
                    turn,
                    context,
                    black_box(&on_first_token),
                )));
            },
            BatchSize::SmallInput,
        );
    });
    session.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(100)
        .warm_up_time(Duration::from_secs(3))
        .measurement_time(Duration::from_secs(10));
    targets = bench_dispatch_boundary
}
criterion_main!(benches);
