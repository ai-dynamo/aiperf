// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use aiperf_core::registry::EndpointId;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use {aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::RawEndpointConfig};
use {
    aiperf_core::model::exchange::measure::ModelResponseMetadata,
    aiperf_core::model::exchange::measure::TurnDispatchOutcome,
};
use {
    aiperf_core::request_execution::dispatch::PreparedEndpointBinding,
    aiperf_core::request_execution::dispatch::Request,
};

use super::*;
use crate::request::turn_execution::local_backend::CoLocatedExecutor;

pub(super) fn control_policy() -> aiperf_core::request_execution::dispatch::OperationControlPolicy {
    aiperf_core::request_execution::dispatch::OperationControlPolicy {
        context_overflow_substrings: Arc::from([]),
        classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
    }
}

pub(super) fn report_channel(
    executor: &dyn RequestExecutor,
    origin: i64,
) -> mpsc::UnboundedReceiver<RequestReportDelivery> {
    let (sender, receiver) = mpsc::unbounded_channel();
    executor
        .configure_measurement(MetricsConfig::default(), origin, sender)
        .unwrap();
    receiver
}

pub(super) async fn accept_reports(
    receiver: &mut mpsc::UnboundedReceiver<RequestReportDelivery>,
    expected: usize,
) -> Vec<aiperf_core::request_execution::dispatch::ReadyRequestReport> {
    let mut seen = std::collections::HashSet::new();
    let mut reports = Vec::with_capacity(expected);
    for _ in 0..expected {
        let delivery = receiver
            .recv()
            .await
            .expect("accepted report was delivered");
        assert!(
            seen.insert(delivery.uuid),
            "report UUID was delivered twice"
        );
        let receipt = delivery
            .result
            .as_ref()
            .map(|ready| ready.receipt)
            .map_err(Clone::clone);
        delivery
            .accepted
            .send(receipt)
            .expect("backend retained report acknowledgement");
        reports.push(delivery.result.expect("request report completed"));
    }
    reports
}

struct RecordingHttpClientFactory {
    client: Mutex<Option<ClientConfig>>,
}

impl RequestExecutorFactory for RecordingHttpClientFactory {
    fn build(&self, _config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>> {
        panic!("configured HTTP execution must use the policy-aware factory method")
    }

    fn build_with_http_client(
        &self,
        _config: ExecutionBackendConfig,
        client: ClientConfig,
    ) -> Result<Rc<dyn RequestExecutor>> {
        *self.client.lock().unwrap() = Some(client);
        Err(anyhow!("recorded configured HTTP client"))
    }
}

#[test]
fn configured_http_factory_forwards_client_policy_to_delegate() {
    let delegate = Arc::new(RecordingHttpClientFactory {
        client: Mutex::new(None),
    });
    let client = ClientConfig {
        request_timeout_ns: Some(17),
        max_response_body_bytes: Some(31),
        ..ClientConfig::default()
    };
    let anchor = RealClockAnchor::now();
    let result = ConfiguredHttpExecutionFactory::new(delegate.clone(), client.clone()).build(
        ExecutionBackendConfig {
            workers: 1,
            coordinator_clock: RealClock::from_anchor(anchor),
            real_clock_anchor: anchor,
            base_urls: vec!["http://127.0.0.1:1".to_owned()],
            model: "fixture-model".to_owned(),
            transport: ExecutionTransportPolicy::default(),
            prepared_endpoints: None,
            credit_materializer: None,
            worker_labels: None,
            virtual_worker_width: None,
            token_accounting: None,
            content_server_base: None,
        },
    );

    assert!(result.is_err());
    assert_eq!(*delegate.client.lock().unwrap(), Some(client));
}

#[test]
fn report_tail_gate_pauses_and_rearms_the_actual_worker_loop() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    aiperf_core::clock::drive_sim_body(clock.clone(), async {
        let reports = Rc::new(WorkerReports::default());
        let (sender, receiver) = mpsc::unbounded_channel();
        let (destination, _deliveries) = mpsc::unbounded_channel::<RequestReportDelivery>();
        sender
            .send(WorkerMessage::Configure {
                config: MetricsConfig::default(),
                origin_ns: 0,
                reports: Arc::new(destination),
            })
            .unwrap();
        let (main, _main_rx) = mpsc::unbounded_channel();
        let worker = report_lifecycle::run_worker_loop_with_reports(
            receiver,
            Rc::new(TestWorkerSink {
                clock: clock.clone(),
            }),
            None,
            clock,
            None,
            CreditReportTx { main, worker: 0 },
            reports.clone(),
        );
        tokio::pin!(worker);
        assert!(futures::poll!(worker.as_mut()).is_pending());
        assert!(reports.accepting.get());
        reports.pending_bytes.set(REPORT_TAIL_BUDGET_BYTES);
        let (reply, mut received) = oneshot::channel();
        sender
            .send(WorkerMessage::FinishReports { cohort: 0, reply })
            .unwrap();
        assert!(futures::poll!(worker.as_mut()).is_pending());
        assert!(matches!(
            received.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert!(
            reports.tail_throttled.get(),
            "the loop actually paused admission"
        );
        assert!(reports.run_tail_throttled.load(Ordering::Acquire));
        reports.pending_bytes.set(0);
        reports.changed.notify_waiters();
        assert!(futures::poll!(worker.as_mut()).is_pending());
        received
            .try_recv()
            .expect("release must re-arm recv")
            .unwrap();
        drop(sender);
        let _ = worker.await;
    });
}

/// Production-shaped companion to the control above. Report settlement grows
/// the tail and then notifies `changed`, so a parked worker sees that
/// notification race messages already queued behind its admission branch.
/// `select!` polls ready branches in random order, so fresh workers repeat the
/// race: none may take a queued message while the tail is at its budget, and
/// release must run the queue in submission order.
#[test]
fn report_tail_growth_with_queued_messages_never_admits_while_throttled() {
    for _ in 0..64 {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(clock.clone(), async {
            let reports = Rc::new(WorkerReports::default());
            let (sender, receiver) = mpsc::unbounded_channel();
            let (destination, _deliveries) = mpsc::unbounded_channel::<RequestReportDelivery>();
            sender
                .send(WorkerMessage::Configure {
                    config: MetricsConfig::default(),
                    origin_ns: 0,
                    reports: Arc::new(destination),
                })
                .unwrap();
            let (main, _main_rx) = mpsc::unbounded_channel();
            let worker = report_lifecycle::run_worker_loop_with_reports(
                receiver,
                Rc::new(TestWorkerSink {
                    clock: clock.clone(),
                }),
                None,
                clock,
                None,
                CreditReportTx { main, worker: 0 },
                reports.clone(),
            );
            tokio::pin!(worker);
            assert!(futures::poll!(worker.as_mut()).is_pending());
            let (first_reply, mut first) = oneshot::channel();
            let (entered, paused) = std::sync::mpsc::sync_channel(1);
            let (resume, release) = oneshot::channel();
            let (last_reply, mut last) = oneshot::channel();
            for message in [
                WorkerMessage::FinishReports {
                    cohort: 0,
                    reply: first_reply,
                },
                WorkerMessage::PauseWorker { entered, release },
                WorkerMessage::FinishReports {
                    cohort: 0,
                    reply: last_reply,
                },
            ] {
                sender.send(message).unwrap();
            }
            reports.pending_bytes.set(REPORT_TAIL_BUDGET_BYTES);
            reports.changed.notify_waiters();
            for _ in 0..4 {
                assert!(futures::poll!(worker.as_mut()).is_pending());
                assert!(
                    matches!(first.try_recv(), Err(oneshot::error::TryRecvError::Empty)),
                    "a queued message was admitted while the tail was at its budget"
                );
                assert!(paused.try_recv().is_err());
                assert!(matches!(
                    last.try_recv(),
                    Err(oneshot::error::TryRecvError::Empty)
                ));
            }
            assert!(reports.tail_throttled.get());
            assert!(reports.run_tail_throttled.load(Ordering::Acquire));
            reports.pending_bytes.set(0);
            reports.changed.notify_waiters();
            assert!(futures::poll!(worker.as_mut()).is_pending());
            first
                .try_recv()
                .expect("release admits the first queued message")
                .unwrap();
            paused
                .try_recv()
                .expect("the second queued message runs next");
            assert!(
                matches!(last.try_recv(), Err(oneshot::error::TryRecvError::Empty)),
                "the third queued message stays behind the second"
            );
            resume.send(()).unwrap();
            assert!(futures::poll!(worker.as_mut()).is_pending());
            last.try_recv()
                .expect("the last queued message runs in order")
                .unwrap();
            drop(sender);
            let _ = worker.await;
        });
    }
}

#[test]
fn colocated_report_tail_gates_execution_before_accepting_another_operation() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    aiperf_core::clock::drive_sim_body(clock.clone(), async {
        let executor = CoLocatedExecutor::new(
            TestWorkerSink {
                clock: clock.clone(),
            },
            None,
            clock,
        );
        executor.set_run_origin(0).unwrap();
        let mut deliveries = report_channel(&executor, 0);
        let reports = executor.reports_for_test();
        reports.pending_bytes.set(REPORT_TAIL_BUDGET_BYTES);
        let first = |_: i64| {};
        let execute = executor.execute_measured(streaming_turn(), measured_context(), &first);
        tokio::pin!(execute);
        assert!(futures::poll!(execute.as_mut()).is_pending());
        assert!(
            reports.entries.borrow().is_empty(),
            "no operation is admitted while full"
        );
        assert!(reports.tail_throttled.get());
        assert!(executor.report_tail_throttled());
        reports.pending_bytes.set(0);
        reports.changed.notify_waiters();
        execute.await.unwrap();
        accept_reports(&mut deliveries, 1).await;
        // `shutdown` joins infrastructure only after the report seal, so the
        // seal is part of the teardown this control exercises.
        executor.seal_reports().await.unwrap();
        executor.shutdown().await.unwrap();
    });
}

#[test]
fn colocated_credit_admission_waits_for_capacity_without_gating_the_receive() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    aiperf_core::clock::drive_sim_body(clock.clone(), async {
        let executor = CoLocatedExecutor::new(
            TestWorkerSink {
                clock: clock.clone(),
            },
            None,
            clock,
        );
        executor.set_run_origin(0).unwrap();
        let mut deliveries = report_channel(&executor, 0);
        let reports = executor.reports_for_test();
        executor.send_credit(routed(streaming_turn())).unwrap();
        let first_delivery = deliveries.recv().await.unwrap();

        reports.pending_bytes.set(REPORT_TAIL_BUDGET_BYTES);
        executor.send_credit(routed(streaming_turn())).unwrap();
        assert_eq!(
            reports.entries.borrow().len(),
            1,
            "the second credit is deferred before reports.accept"
        );
        assert!(
            deliveries.try_recv().is_err(),
            "no second operation starts while the tail is full"
        );

        // Buffered returns still drain at the budget: the receive is not the
        // admission gate, and must remain available to unblock operations.
        let first = executor.next_credit_report().await.unwrap();
        assert!(matches!(first.kind, CreditReportKind::FirstToken(_)));

        reports.pending_bytes.set(0);
        reports.changed.notify_waiters();
        let returned = executor.next_credit_report().await.unwrap();
        assert!(matches!(returned.kind, CreditReportKind::CreditReturn(_)));
        assert_eq!(
            reports.entries.borrow().len(),
            2,
            "the capacity notification admits the queued credit"
        );
        let second_delivery = deliveries.recv().await.unwrap();
        for delivery in [first_delivery, second_delivery] {
            let receipt = delivery
                .result
                .as_ref()
                .map(|ready| ready.receipt)
                .map_err(Clone::clone);
            delivery.accepted.send(receipt).unwrap();
        }
        let mut returned = executor.next_credit_report().await.unwrap();
        while !matches!(returned.kind, CreditReportKind::CreditReturn(_)) {
            returned = executor.next_credit_report().await.unwrap();
        }
        executor.seal_reports().await.unwrap();
        executor.shutdown().await.unwrap();
    });
}

#[test]
fn colocated_parked_credit_receive_rearms_after_an_empty_fifo_gains_deferred_credits() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    aiperf_core::clock::drive_sim_body(clock.clone(), async {
        let executor = CoLocatedExecutor::new(
            TestWorkerSink {
                clock: clock.clone(),
            },
            None,
            clock,
        );
        executor.set_run_origin(0).unwrap();
        let mut deliveries = report_channel(&executor, 0);
        let reports = executor.reports_for_test();
        // Model a full unaccepted tail without allocating 64 MiB. No command or
        // execution return exists when the receiver first parks.
        reports.pending_bytes.set(REPORT_TAIL_BUDGET_BYTES);
        let next = executor.next_credit_report();
        tokio::pin!(next);
        assert!(futures::poll!(next.as_mut()).is_pending());

        let ids = [
            Uuid::from_u128(101),
            Uuid::from_u128(102),
            Uuid::from_u128(103),
        ];
        for uuid in ids {
            let mut turn = streaming_turn();
            turn.request.uuid = uuid;
            executor.send_credit(routed(turn)).unwrap();
        }
        assert!(futures::poll!(next.as_mut()).is_pending());
        assert!(
            reports.entries.borrow().is_empty(),
            "a full tail still gates admission"
        );
        assert!(executor.report_tail_throttled());

        // An acknowledgement releases capacity while that SAME receive is
        // pending. With an entry-time nonempty-FIFO select guard, its notifier
        // was disabled and this poll never re-ran the admission pump.
        reports.pending_bytes.set(0);
        reports.changed.notify_waiters();
        assert!(futures::poll!(next.as_mut()).is_pending());
        {
            let entries = reports.entries.borrow();
            assert_eq!(
                entries.len(),
                ids.len(),
                "capacity must wake the parked receive"
            );
            for (index, uuid) in ids.iter().enumerate() {
                assert_eq!(
                    entries[uuid].lease.sequence,
                    index as u64 + 1,
                    "FIFO admission"
                );
            }
        }

        let mut returned = std::collections::HashSet::new();
        let mut report = next.await.unwrap();
        loop {
            if matches!(report.kind, CreditReportKind::CreditReturn(_)) {
                assert!(
                    returned.insert(report.uuid),
                    "one terminal return per credit"
                );
                if returned.len() == ids.len() {
                    break;
                }
            }
            report = executor.next_credit_report().await.unwrap();
        }
        assert_eq!(returned, ids.into_iter().collect());
        let accepted = accept_reports(&mut deliveries, ids.len()).await;
        assert_eq!(
            accepted
                .iter()
                .map(|report| report.uuid)
                .collect::<std::collections::HashSet<_>>(),
            returned
        );
        executor.seal_reports().await.unwrap();
        assert!(reports.entries.borrow().is_empty());
        assert_eq!(reports.pending_bytes.get(), 0);
        executor.shutdown().await.unwrap();
    });
}

#[test]
fn credit_materializer_is_object_safe_and_dataset_free() {
    use aiperf_core::dispatch::turn::TurnToSend;
    use aiperf_core::model::exchange::credit::CreditIdentity;
    use aiperf_core::model::exchange::credit::TurnAccounting;
    use aiperf_workloads::multiturn::CreditMaterializer;
    use anyhow::Result;

    struct FixedMaterializer(TurnToSend);

    impl CreditMaterializer for FixedMaterializer {
        fn materialize(
            &self,
            _identity: CreditIdentity,
            _request_id: Uuid,
            _phase: aiperf_core::model::exchange::credit::CreditPhase,
        ) -> Result<TurnToSend> {
            Ok(self.0.clone())
        }
    }

    let turn = streaming_turn();
    // Convert PreparedTurn to TurnToSend for the test
    let turn_to_send = TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid: turn.request.uuid,
        effective_model: Some(turn.model.clone()),
        conversation_id: "conversation".to_string(),
        x_correlation_id: "session".to_string(),
        request_correlation_id: "session".to_string(),
        turn_index: 0,
        num_turns: 1,
        input_length: turn.request.input_length,
        input_tokens: Some(turn.request.input_length as u64),
        max_output_tokens: turn.request.max_output_tokens,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: turn.request.body,
        request_headers: turn.request.headers,
        request_parameters: turn.request.parameters,
        endpoint_path: turn.request.endpoint_path,
        endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key: match turn.endpoint {
                    PreparedEndpointBinding::Prepared(ref ref_) => ref_.key,
                },
                endpoint_id: match turn.endpoint {
                    PreparedEndpointBinding::Prepared(ref ref_) => ref_.endpoint_id.clone(),
                },
            },
        ),
        streaming: turn.request.streaming,
        audio_duration_seconds: None,
        image_count: turn.request.image_count,
        num_choices: turn.request.num_choices,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: TurnAccounting::Session,
        data_policy: turn.data_policy,
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
        cancel_after_ns: turn.request.cancel_after_ns,
        url_index: turn.request.url_index,
        deferred_body: turn.deferred.is_some(),
        session: aiperf_core::dispatch::turn::SampledSession {
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            backend: std::rc::Rc::new(aiperf_workloads::multiturn::AuthoredTurnBackend {
                planned_turns: 1,
                is_owner_managed: false,
            }),
        },
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    };
    let erased: Box<dyn CreditMaterializer> = Box::new(FixedMaterializer(turn_to_send.clone()));
    let got = erased
        .materialize(
            CreditIdentity {
                cache_bust: None,
                conversation_id: "conversation".to_string(),
                x_correlation_id: "session".to_string(),
                turn_index: 0,
                num_turns: 1,
            },
            Uuid::nil(),
            turn_to_send.credit_phase,
        )
        .expect("materialize");
    assert_eq!(got.effective_model, turn_to_send.effective_model);
}

// Least-loaded sticky routing is the sole centralized worker-assignment
// policy, and every credit routes through `CentralizedRouterAdapter` (see
// `aiperf_workloads::scheduling::centralized_router`'s own unit tests for its sticky-parity,
// tie-break, and worker-loss coverage) plus this module's own
// `least_loaded_*` executor-level tests below (multi-turn sticky parity
// and fail-fast worker loss observed through `send_credit`/
// `next_credit_report`).

/// A routed credit with no per-turn capabilities.
fn routed(turn: PreparedTurn) -> RoutedCredit {
    RoutedCredit {
        turn,
        context: measured_context(),
        cancellation: CreditCancellation::none(),
        responses: CreditResponses::none(),
    }
}

/// Coordinator-known arrival facts for a fixture turn. `MeasuredContext`
/// has no `Default`, so the tests build the same all-neutral context the
/// coordinator would forward for a one-turn fixture dispatch.
fn measured_context() -> MeasuredContext {
    MeasuredContext {
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        arrival_ns: 0,
        input_length: 1,
        requested_output_length: 4,
        metadata: RequestMetricMetadata::default(),
        report: aiperf_core::request_execution::dispatch::ReportDemand {
            ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
            raw_exchange: false,
            response_capture: false,
        },
        control_policy: control_policy(),
    }
}

#[derive(Default)]
struct RecordingObserver {
    events: RefCell<Vec<&'static str>>,
}

impl RequestObserver for RecordingObserver {
    fn on_arrival(&self, _uuid: Uuid, _at_ns: i64, _input: usize, _output: usize) {
        self.events.borrow_mut().push("arrival");
    }

    fn on_admit(&self, _uuid: Uuid, _at_ns: i64, _reused_input_tokens: usize) {
        self.events.borrow_mut().push("admit");
    }

    fn on_token(&self, _uuid: Uuid, _at_ns: i64) {
        self.events.borrow_mut().push("token");
    }

    fn on_terminal(&self, _uuid: Uuid, _status: ReplayTerminalStatus) {
        self.events.borrow_mut().push("terminal");
    }
}

struct TestWorkerSink {
    clock: Rc<dyn Clock>,
}

struct TestSinkBuilder;

impl ExecutionSinkBuilder for TestSinkBuilder {
    type Sink = TestWorkerSink;

    fn label(&self) -> &'static str {
        "test"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker_id: usize) -> Result<Self::Sink> {
        Ok(TestWorkerSink { clock })
    }
}

#[test]
fn processor_execution_startup_failure_joins_every_started_worker() {
    use {
        crate::kernel::thread_inventory::ThreadEvent,
        crate::kernel::thread_inventory::ThreadInventory,
        crate::kernel::thread_inventory::ThreadRole,
    };

    struct FailingStartup;
    impl ExecutionSinkBuilder for FailingStartup {
        type Sink = TestWorkerSink;

        fn label(&self) -> &'static str {
            "startup-fault"
        }

        fn build_sink(&self, clock: Rc<dyn Clock>, worker: usize) -> Result<Self::Sink> {
            anyhow::ensure!(worker != 1, "injected execution startup failure");
            Ok(TestWorkerSink { clock })
        }
    }

    let inventory = ThreadInventory::default();
    let result = inventory.observe(|| {
        ThreadPerCoreExecutor::new(
            FailingStartup,
            4,
            Rc::new(aiperf_core::clock::SimClock::new()),
            RealClockAnchor::now(),
            None,
        )
    });
    let error = result.err().unwrap();
    assert!(format!("{error:#}").contains("injected execution startup failure"));
    let events = inventory.events();
    let started = events
        .iter()
        .filter_map(|event| match event {
            ThreadEvent::Started(ThreadRole::Execution, id) => Some(*id),
            _ => None,
        })
        .collect::<std::collections::HashSet<_>>();
    let joined = events
        .iter()
        .filter_map(|event| match event {
            ThreadEvent::Joined(id) => Some(*id),
            _ => None,
        })
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(started.len(), 2, "{events:?}");
    assert_eq!(started, joined, "{events:?}");
}

#[derive(Clone, Copy)]
enum CreditFaultAction {
    Complete,
    Block,
}

#[derive(Default)]
struct CreditFaultState {
    actions: Mutex<HashMap<Uuid, CreditFaultAction>>,
    started: Mutex<HashMap<Uuid, std::sync::mpsc::SyncSender<()>>>,
    report_pump: Mutex<Option<(oneshot::Sender<()>, tokio::task::JoinHandle<usize>)>>,
    report_received: Arc<Notify>,
}

impl CreditFaultState {
    fn insert(&self, uuid: Uuid, action: CreditFaultAction) -> std::sync::mpsc::Receiver<()> {
        let (started, wait) = std::sync::mpsc::sync_channel(1);
        self.actions.lock().unwrap().insert(uuid, action);
        self.started.lock().unwrap().insert(uuid, started);
        wait
    }

    fn signal_started(&self, uuid: Uuid) {
        if let Some(started) = self.started.lock().unwrap().remove(&uuid) {
            let _ = started.send(());
        }
    }
}

struct CreditFaultSinkBuilder {
    state: Arc<CreditFaultState>,
}

impl ExecutionSinkBuilder for CreditFaultSinkBuilder {
    type Sink = CreditFaultSink;

    fn label(&self) -> &'static str {
        "credit-fault"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker_id: usize) -> Result<Self::Sink> {
        Ok(CreditFaultSink {
            clock,
            state: self.state.clone(),
        })
    }
}

struct CreditFaultSink {
    clock: Rc<dyn Clock>,
    state: Arc<CreditFaultState>,
}

#[async_trait(?Send)]
impl WorkerSink for CreditFaultSink {
    fn set_run_origin(&self, _origin_ns: i64) {}

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(&self, _turn: &TurnToSend) -> ModelEndpoint {
        ModelEndpoint::default()
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }
}

#[async_trait(?Send)]
impl Dispatcher for CreditFaultSink {
    fn inference_dimensions(&self, _: &Request) -> ModelEndpoint {
        ModelEndpoint::default()
    }
    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let uuid = turn.request.uuid;
        let _ = report.begin_response_capture();
        let _ = report.freeze_control(None);
        let _ = report.prove_exchange_absent(
            aiperf_core::request_execution::dispatch::PayloadAbsenceReason::NoExchangeProduced,
        );
        let action = self
            .state
            .actions
            .lock()
            .unwrap()
            .get(&uuid)
            .copied()
            .unwrap_or(CreditFaultAction::Complete);
        match action {
            CreditFaultAction::Block => {
                self.state.signal_started(uuid);
                std::future::pending().await
            }
            CreditFaultAction::Complete => {
                self.state.signal_started(uuid);

                observer.on_admit(uuid, 0, 0);
                observer.on_token(uuid, 0);
                observer.on_response_settled(uuid);
                Ok(DispatchResult {
                    grpc_commit: None,
                    provider_origin: None,
                    outcome: TurnDispatchOutcome {
                        completion_error:
                            aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                        chat_capture: None,

                        start_ns: self.clock.now_ns(),
                        end_ns: self.clock.now_ns(),
                        last_content_ns: None,
                        terminal: ReplayTerminalStatus::Completed,
                        response_text: String::new(),
                        model_response: ModelResponseMetadata::default(),
                        prompt_tokens: None,
                        completion_tokens: None,
                        http: aiperf_core::model::exchange::measure::RequestTrace::default(),
                    },
                })
            }
        }
    }
}

fn fault_executor(state: Arc<CreditFaultState>) -> ThreadPerCoreExecutor<CreditFaultSinkBuilder> {
    fault_executor_with_reports(state, None)
}

fn fault_executor_with_reports(
    state: Arc<CreditFaultState>,
    reports: Option<Vec<mpsc::UnboundedSender<RequestReportDelivery>>>,
) -> ThreadPerCoreExecutor<CreditFaultSinkBuilder> {
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let executor = ThreadPerCoreExecutor::new(
        CreditFaultSinkBuilder { state },
        2,
        clock.clone(),
        anchor,
        None,
    )
    .unwrap();
    let origin = clock.now_ns();
    executor.set_run_origin(origin).unwrap();
    if let Some(reports) = reports {
        let reports = reports
            .into_iter()
            .map(|sender| Arc::new(sender) as Arc<dyn RequestReportDestination>)
            .collect();
        executor
            .configure_worker_measurement(MetricsConfig::default(), origin, reports)
            .unwrap();
        return executor;
    }
    let mut receiver = report_channel(&executor, origin);
    let (stop, mut stopped) = oneshot::channel();
    let report_received = executor.dimension_sink.state.report_received.clone();
    let pump = tokio::spawn(async move {
        let mut seen = std::collections::HashSet::new();
        loop {
            let delivery = tokio::select! {
                _ = &mut stopped => break,
                delivery = receiver.recv() => delivery.expect("report pump remains owned until seal"),
            };
            assert!(seen.insert(delivery.uuid), "duplicate report identity");
            let receipt = delivery
                .result
                .as_ref()
                .map(|ready| ready.receipt)
                .map_err(Clone::clone);
            let _ = delivery.accepted.send(receipt);
            report_received.notify_one();
        }
        assert!(
            receiver.try_recv().is_err(),
            "report appeared after sealed acknowledgement"
        );
        seen.len()
    });
    *executor.dimension_sink.state.report_pump.lock().unwrap() = Some((stop, pump));
    executor
}

#[tokio::test(flavor = "current_thread")]
async fn worker_report_recovery_uses_only_the_paired_destination() {
    let (first, mut first_reports) = mpsc::unbounded_channel();
    let (second, mut second_reports) = mpsc::unbounded_channel();
    let executor = fault_executor_with_reports(
        Arc::new(CreditFaultState::default()),
        Some(vec![first, second]),
    );
    assert_eq!(executor.execution_workers().len(), executor.inflight.len());
    for (worker, thread) in executor
        .execution_workers()
        .iter()
        .zip(executor.threads.borrow().iter())
    {
        assert_eq!(Some(worker.thread_name.as_str()), thread.thread().name());
        assert!(worker.record_label.is_none());
    }
    let uuid = Uuid::new_v4();
    let demand = aiperf_core::request_execution::dispatch::ReportDemand {
        ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
        raw_exchange: false,
        response_capture: false,
    };
    let lease = executor.register_report(1, uuid, 0, demand).unwrap();
    let (sender, mut issues) = mpsc::unbounded_channel();
    lease
        .issue
        .set(Arc::new(TestCreditIssue {
            forwarded: AtomicBool::new(false),
            sender,
        }))
        .ok()
        .unwrap();
    executor.recover_worker_reports(1);
    assert_eq!(issues.try_recv().unwrap(), 1);
    let delivery = second_reports
        .try_recv()
        .expect("paired processor receives recovery");
    assert_eq!(delivery.uuid, uuid);
    assert!(first_reports.try_recv().is_err());
    delivery
        .accepted
        .send(Err(RequestReportError::TaskPanicked))
        .unwrap();
    executor.finish_recovered_reports(0).await;
    assert_eq!(lease.delivery.load(Ordering::Acquire), 3);
    executor.recover_worker_reports(1);
    assert!(
        second_reports.try_recv().is_err(),
        "recovery must not replay a settled report"
    );
    // The synthetic lease exercised coordinator recovery only; workers own no
    // corresponding request and can seal their empty cohorts normally.
    executor.report_registries[1].borrow_mut().leases.clear();
    finish_fault_executor(&executor).await.unwrap();
}

struct ObservedProcessorDestination {
    inner: Arc<dyn RequestReportDestination>,
    delivered: Arc<Notify>,
    count: Arc<AtomicUsize>,
}

impl RequestReportDestination for ObservedProcessorDestination {
    fn deliver(&self, delivery: RequestReportDelivery) -> Result<(), RequestReportDelivery> {
        self.inner.deliver(delivery)?;
        self.count.fetch_add(1, Ordering::SeqCst);
        self.delivered.notify_one();
        Ok(())
    }

    fn transfer_records(&self, records: Vec<(Uuid, RecordIngest)>) -> Result<()> {
        self.inner.transfer_records(records)
    }
}

fn assert_paired_thread_inventory(inventory: &thread_inventory::ThreadInventory) {
    use thread_inventory::{ThreadEvent, ThreadRole};

    let events = inventory.events();
    let started = |role| {
        events
            .iter()
            .filter_map(|event| match event {
                ThreadEvent::Started(observed, id) if *observed == role => Some(*id),
                _ => None,
            })
            .collect::<std::collections::HashSet<_>>()
    };
    let execution = started(ThreadRole::Execution);
    let processors = started(ThreadRole::RecordProcessor);
    let joined: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            ThreadEvent::Joined(id) => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(execution.len(), 2);
    assert_eq!(processors.len(), 2);
    assert_eq!(joined.len(), 4);
    assert_eq!(
        joined
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        4
    );
    assert!(joined[..2].iter().all(|id| execution.contains(id)));
    assert!(joined[2..].iter().all(|id| processors.contains(id)));
}

#[tokio::test(flavor = "current_thread")]
async fn processor_panic_after_delivery_fails_report_once_without_worker_loss() {
    let inventory = thread_inventory::ThreadInventory::default();
    inventory
        .observe_future(paired_processor_failure(false))
        .await;
    assert_paired_thread_inventory(&inventory);
}

#[tokio::test(flavor = "current_thread")]
async fn worker_panic_before_delivery_recovers_once_into_live_processor() {
    let inventory = thread_inventory::ThreadInventory::default();
    inventory
        .observe_future(paired_processor_failure(true))
        .await;
    assert_paired_thread_inventory(&inventory);
}

struct RetainedTestDestination {
    worker: usize,
    records: mpsc::UnboundedSender<(usize, Vec<(Uuid, RecordIngest)>)>,
}

impl RequestReportDestination for RetainedTestDestination {
    fn deliver(&self, delivery: RequestReportDelivery) -> Result<(), RequestReportDelivery> {
        let receipt = delivery
            .result
            .as_ref()
            .map(|ready| ready.receipt)
            .map_err(Clone::clone);
        let _ = delivery.accepted.send(receipt);
        Ok(())
    }

    fn transfer_records(&self, records: Vec<(Uuid, RecordIngest)>) -> Result<()> {
        self.records
            .send((self.worker, records))
            .map_err(|_| anyhow!("test retained intake closed"))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn sealed_observers_transfer_once_to_paired_destinations_before_worker_join() {
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let executor = ThreadPerCoreExecutor::new(
        CreditFaultSinkBuilder {
            state: Arc::new(CreditFaultState::default()),
        },
        2,
        clock.clone(),
        anchor,
        None,
    )
    .unwrap();
    let origin = clock.now_ns();
    executor.set_run_origin(origin).unwrap();
    let (sender, mut received) = mpsc::unbounded_channel();
    executor
        .configure_worker_measurement(
            MetricsConfig::default(),
            origin,
            (0..2)
                .map(|worker| {
                    Arc::new(RetainedTestDestination {
                        worker,
                        records: sender.clone(),
                    }) as Arc<dyn RequestReportDestination>
                })
                .collect(),
        )
        .unwrap();
    assert!(executor.transfer_records(origin).is_err());
    assert!(received.try_recv().is_err());
    let mut turn = streaming_turn();
    let uuid = Uuid::new_v4();
    turn.request.uuid = uuid;
    executor.send_credit(routed(turn)).unwrap();
    let worker = loop {
        let report = executor.next_credit_report().await.unwrap();
        if matches!(report.kind, CreditReportKind::CreditReturn(_)) {
            break report.worker;
        }
    };
    executor.seal_reports().await.unwrap();
    executor.transfer_records(clock.now_ns()).unwrap();
    let mut partitions = HashMap::new();
    for _ in 0..2 {
        let (worker, records) = received.try_recv().unwrap();
        assert!(partitions.insert(worker, records).is_none());
    }
    assert_eq!(partitions[&worker].len(), 1);
    assert_eq!(partitions[&worker][0].0, uuid);
    assert_eq!(partitions.values().map(Vec::len).sum::<usize>(), 1);
    assert!(executor.transfer_records(clock.now_ns()).is_err());
    assert!(executor.drain_records(clock.now_ns()).is_err());
    assert!(
        received.try_recv().is_err(),
        "second extraction must not send empty replacements"
    );
    assert_eq!(executor.local_worker_losses(), 0);
    executor.shutdown().await.unwrap();
}

async fn finish_fault_executor(
    executor: &ThreadPerCoreExecutor<CreditFaultSinkBuilder>,
) -> Result<()> {
    let sealed = executor.seal_reports().await;
    let pump = executor
        .dimension_sink
        .state
        .report_pump
        .lock()
        .unwrap()
        .take();
    if let Some((stop, pump)) = pump {
        let _ = stop.send(());
        pump.await.expect("report pump joined after sealed cohort");
    }
    let joined = executor.shutdown().await;
    match (sealed, joined) {
        (Ok(()), joined) => joined,
        (Err(error), Ok(())) => Err(error),
        (Err(error), Err(joined)) => {
            Err(error.context(format!("infrastructure also failed: {joined:#}")))
        }
    }
}

#[async_trait(?Send)]
impl WorkerSink for TestWorkerSink {
    fn set_run_origin(&self, _origin_ns: i64) {}

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(&self, _turn: &TurnToSend) -> ModelEndpoint {
        ModelEndpoint::default()
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }
}

#[async_trait(?Send)]
impl Dispatcher for TestWorkerSink {
    fn inference_dimensions(&self, _: &Request) -> ModelEndpoint {
        ModelEndpoint::default()
    }
    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let uuid = turn.request.uuid;
        let _ = report.begin_response_capture();
        let _ = report.freeze_control(None);
        let _ = report.prove_exchange_absent(
            aiperf_core::request_execution::dispatch::PayloadAbsenceReason::NoExchangeProduced,
        );

        observer.on_admit(uuid, 0, 0);
        observer.on_token(uuid, 0);
        on_first_token(0);
        observer.on_response_settled(uuid);
        Ok(DispatchResult {
            grpc_commit: None,
            provider_origin: None,
            outcome: TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                chat_capture: None,

                start_ns: self.clock.now_ns(),
                end_ns: self.clock.now_ns(),
                last_content_ns: None,
                terminal: ReplayTerminalStatus::Completed,
                response_text: String::new(),
                model_response: ModelResponseMetadata::default(),
                prompt_tokens: None,
                completion_tokens: None,
                http: aiperf_core::model::exchange::measure::RequestTrace::default(),
            },
        })
    }
}

#[test]
fn accepted_queued_credit_is_recovered_once_after_unexpected_worker_exit() {
    aiperf_core::clock::drive_sim_body(Rc::new(aiperf_core::clock::SimClock::new()), async {
        let (worker_sender, worker_receiver) = mpsc::unbounded_channel();
        let (return_sender, return_receiver) = mpsc::unbounded_channel();
        let (exit_sender, exit_receiver) = mpsc::unbounded_channel();
        let (report_sender, mut report_receiver) = mpsc::unbounded_channel();
        let executor = ThreadPerCoreExecutor::<TestSinkBuilder> {
            senders: RefCell::new(Some(vec![worker_sender])),
            threads: RefCell::new(Vec::new()),
            execution_workers: Vec::new(),
            inflight: vec![WorkerLoad::default()],
            centralized_router: CentralizedRouterAdapter::new(1).unwrap(),
            run_origin_ns: Cell::new(Some(0)),
            submission_sequence: Cell::new(0),
            admission_closed: Cell::new(false),
            reports_sealed: Cell::new(false),
            report_senders: RefCell::new(Some(vec![Arc::new(report_sender)])),
            report_tail_throttled: Arc::new(AtomicBool::new(false)),
            report_registries: vec![RefCell::new(ReportRegistry::default())],
            recovery_report_acks: RefCell::new(Vec::new()),
            worker_exit_seen: vec![Cell::new(false)],
            dimension_sink: TestWorkerSink {
                clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            },
            credit_returns: CreditReturnStream {
                sender: return_sender,
                receiver: RefCell::new(return_receiver),
                exit_receiver: RefCell::new(exit_receiver),
                synthetic_returns: RefCell::new(VecDeque::new()),
                poll_synthetic_first: Cell::new(true),
            },
            credit_registries: vec![RefCell::new(HashMap::new())],
            recovering_workers: vec![Cell::new(RecoveryScope::None)],
            recovery_queue: RefCell::new(VecDeque::with_capacity(1)),
            credit_cancellation: PlacementCancellation::new(),
            lost_workers: Cell::new(0),
        };
        let mut turn = streaming_turn();
        let uuid = Uuid::new_v4();
        turn.request.uuid = uuid;

        executor.send_credit(routed(turn)).unwrap();
        drop(worker_receiver);
        exit_sender
            .send(WorkerExitNotice {
                worker: 0,
                reason: WorkerExitReason::Unexpected,
            })
            .unwrap();

        let report = executor
            .next_credit_report()
            .await
            .expect("credit return stream closed before recovery");
        assert_eq!(report.uuid, uuid);
        assert!(matches!(
            report.kind,
            CreditReportKind::ExecutionDeliveryFailed(RequestReportError::TaskPanicked)
        ));
        assert_eq!(executor.inflight[0].inflight.get(), 0);
        let failed = report_receiver.recv().await.unwrap();
        assert_eq!(failed.uuid, uuid);
        assert!(failed.result.is_err());
        let _ = failed.accepted.send(
            failed
                .result
                .as_ref()
                .map(|ready| ready.receipt)
                .map_err(Clone::clone),
        );
    });
}

#[tokio::test(flavor = "current_thread")]
async fn send_credit_settles_the_router_reservation_when_the_worker_channel_is_closed() {
    // send_credit's failure paths must release both the local `inflight`
    // counter and the routing `dispatch_credit` reservation
    // `route_via_centralized_router` already made. This proves the
    // `Closed`-enqueue-result branch settles it synchronously, without
    // relying on a later `worker_loss` to discard it.
    let (worker_sender, worker_receiver) = mpsc::unbounded_channel();
    let (return_sender, return_receiver) = mpsc::unbounded_channel();
    let (_exit_sender, exit_receiver) = mpsc::unbounded_channel();
    let (report_sender, mut report_receiver) = mpsc::unbounded_channel();
    let executor = ThreadPerCoreExecutor::<TestSinkBuilder> {
        senders: RefCell::new(Some(vec![worker_sender])),
        threads: RefCell::new(Vec::new()),
        execution_workers: Vec::new(),
        inflight: vec![WorkerLoad::default()],
        centralized_router: CentralizedRouterAdapter::new(1).unwrap(),
        run_origin_ns: Cell::new(Some(0)),
        submission_sequence: Cell::new(0),
        admission_closed: Cell::new(false),
        reports_sealed: Cell::new(false),
        report_senders: RefCell::new(Some(vec![Arc::new(report_sender)])),
        report_tail_throttled: Arc::new(AtomicBool::new(false)),
        report_registries: vec![RefCell::new(ReportRegistry::default())],
        recovery_report_acks: RefCell::new(Vec::new()),
        worker_exit_seen: vec![Cell::new(false)],
        dimension_sink: TestWorkerSink {
            clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        },
        credit_returns: CreditReturnStream {
            sender: return_sender,
            receiver: RefCell::new(return_receiver),
            exit_receiver: RefCell::new(exit_receiver),
            synthetic_returns: RefCell::new(VecDeque::new()),
            poll_synthetic_first: Cell::new(true),
        },
        credit_registries: vec![RefCell::new(HashMap::new())],
        recovering_workers: vec![Cell::new(RecoveryScope::None)],
        recovery_queue: RefCell::new(VecDeque::with_capacity(1)),
        credit_cancellation: PlacementCancellation::new(),
        lost_workers: Cell::new(0),
    };
    // Close the worker's channel BEFORE the credit is ever sent, so
    // `try_enqueue_credit`'s `sender.try_send` deterministically returns
    // `Closed` rather than racing a real worker thread.
    drop(worker_receiver);

    let mut turn = streaming_turn();
    let uuid = Uuid::new_v4();
    turn.request.uuid = uuid;

    let error = executor.send_credit(routed(turn)).unwrap_err();
    assert!(
        error.to_string().contains("stopped before accepting"),
        "unexpected error: {error}"
    );
    assert_eq!(
        executor.inflight[0].inflight.get(),
        0,
        "local in-flight depth must be released"
    );
    assert_eq!(
        executor.centralized_router.test_only_active_credit_count(0),
        0,
        "the routing reservation must be released, not leaked"
    );
    assert!(executor.report_registries[0].borrow().leases.is_empty());
    assert!(report_receiver.try_recv().is_err());
}

/// The bounded prune reclaims exactly what both registry readers already
/// treat as resolved, and nothing a reader can still need.
#[test]
fn report_registry_prune_reclaims_only_delivered_obligations() {
    let demand = aiperf_core::request_execution::dispatch::ReportDemand {
        ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
        raw_exchange: false,
        response_capture: false,
    };
    let mut registry = ReportRegistry::default();
    let mut leases = Vec::new();
    for sequence in 1..=(REPORT_REGISTRY_PRUNE_SCAN as u64 * 4) {
        let lease = ReportLease::new(Uuid::new_v4(), sequence, demand);
        registry.order.push_back(lease.uuid);
        registry.leases.insert(lease.uuid, lease.clone());
        leases.push(lease);
    }
    // Every obligation is still in flight: a full rotation reclaims none.
    for _ in 0..leases.len() {
        registry.prune();
    }
    assert_eq!(registry.leases.len(), leases.len());

    // A failed obligation stays in the registry: the report barrier still
    // reads its state and its recorded failure.
    let failed = ReportLease::new(Uuid::new_v4(), 1000, demand);
    let _ = failed.failure.set(RequestReportError::TaskPanicked);
    failed.delivery.store(3, Ordering::Release);
    registry.order.push_back(failed.uuid);
    registry.leases.insert(failed.uuid, failed.clone());

    // Deliver half of the in-flight set. Reclaiming them must not need a
    // sweep of the whole registry, and must not disturb the other half.
    for lease in leases.iter().take(leases.len() / 2) {
        lease.delivery.store(2, Ordering::Release);
    }
    for _ in 0..leases.len() {
        registry.prune();
    }
    assert_eq!(registry.leases.len(), leases.len() / 2 + 1);
    assert!(registry.leases.contains_key(&failed.uuid));
    assert!(
        leases[leases.len() / 2..]
            .iter()
            .all(|lease| registry.leases.contains_key(&lease.uuid))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn worker_panic_recovers_credit_still_queued_after_acceptance() {
    let executor = fault_executor(Arc::new(CreditFaultState::default()));
    let worker = executor.senders.borrow().as_ref().unwrap()[0].clone();
    let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
    let (release, released) = oneshot::channel();
    worker
        .send(WorkerMessage::PauseWorker {
            entered,
            release: released,
        })
        .unwrap();
    entered_rx.recv().unwrap();
    worker.send(WorkerMessage::PanicWorker).unwrap();
    let mut turn = streaming_turn();
    let uuid = Uuid::new_v4();
    turn.request.uuid = uuid;
    executor.send_credit(routed(turn)).unwrap();
    assert_eq!(
        executor.credit_registries[0]
            .borrow()
            .get(&uuid)
            .map(|lease| lease.current_state()),
        Some(CreditState::AcceptedQueued)
    );

    let _ = release.send(());
    let failed_thread = executor.threads.borrow_mut().remove(0);
    assert!(join_worker_threads(vec![failed_thread]).is_err());
    let Poll::Ready(Some(report)) = futures::poll!(executor.next_credit_report()) else {
        panic!("queued credit was not recovered after its worker joined");
    };
    assert_eq!(report.uuid, uuid);
    assert!(matches!(
        report.kind,
        CreditReportKind::ExecutionDeliveryFailed(RequestReportError::TaskPanicked)
    ));
    assert_eq!(executor.inflight[0].inflight.get(), 0);
    assert!(executor.credit_registries[0].borrow().is_empty());
    assert!(finish_fault_executor(&executor).await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn worker_panic_recovers_credit_running_in_join_set() {
    let state = Arc::new(CreditFaultState::default());
    let executor = fault_executor(state.clone());
    let mut turn = streaming_turn();
    let uuid = Uuid::new_v4();
    turn.request.uuid = uuid;
    let started = state.insert(uuid, CreditFaultAction::Block);
    executor.send_credit(routed(turn)).unwrap();
    started.recv().unwrap();
    assert_eq!(
        executor.credit_registries[0]
            .borrow()
            .get(&uuid)
            .map(|lease| lease.current_state()),
        Some(CreditState::Running)
    );

    let worker = executor.senders.borrow().as_ref().unwrap()[0].clone();
    worker.send(WorkerMessage::PanicWorker).unwrap();
    let failed_thread = executor.threads.borrow_mut().remove(0);
    assert!(join_worker_threads(vec![failed_thread]).is_err());
    let Poll::Ready(Some(report)) = futures::poll!(executor.next_credit_report()) else {
        panic!("running credit was not recovered after its worker joined");
    };
    assert_eq!(report.uuid, uuid);
    assert!(matches!(
        report.kind,
        CreditReportKind::ExecutionDeliveryFailed(RequestReportError::TaskPanicked)
    ));
    assert_eq!(executor.inflight[0].inflight.get(), 0);
    assert!(finish_fault_executor(&executor).await.is_err());
}

struct TestCreditIssue {
    forwarded: AtomicBool,
    sender: mpsc::UnboundedSender<usize>,
}

impl aiperf_core::request_execution::credit::CreditIssue for TestCreditIssue {
    fn forward(&self, worker: usize) -> Result<()> {
        if !self.forwarded.swap(true, Ordering::AcqRel) {
            self.sender
                .send(worker)
                .map_err(|_| anyhow!("issue intake closed"))?;
        }
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn worker_forwards_owned_issue_before_report_delivery() {
    let executor = fault_executor(Arc::new(CreditFaultState::default()));
    let (sender, mut issues) = mpsc::unbounded_channel();
    let credit = routed(streaming_turn());
    let uuid = credit.turn.request.uuid;
    executor
        .send_credit_with_issue(
            credit,
            Arc::new(TestCreditIssue {
                forwarded: AtomicBool::new(false),
                sender,
            }),
        )
        .unwrap();
    let worker = issues.recv().await.unwrap();
    let terminal = loop {
        let report = executor.next_credit_report().await.unwrap();
        if matches!(report.kind, CreditReportKind::CreditReturn(_)) {
            break report;
        }
    };
    assert_eq!(terminal.uuid, uuid);
    assert_eq!(terminal.worker, worker);
    finish_fault_executor(&executor).await.unwrap();
    assert!(issues.try_recv().is_err(), "issue forwarded more than once");
}

struct RejectedCreditIssue;

impl aiperf_core::request_execution::credit::CreditIssue for RejectedCreditIssue {
    fn forward(&self, _worker: usize) -> Result<()> {
        Err(anyhow!("test issue forwarding refused"))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn worker_issue_forward_failure_settles_without_orphan_report_or_worker_loss() {
    let (first, mut first_reports) = mpsc::unbounded_channel();
    let (second, mut second_reports) = mpsc::unbounded_channel();
    let executor = fault_executor_with_reports(
        Arc::new(CreditFaultState::default()),
        Some(vec![first, second]),
    );
    let credit = routed(streaming_turn());
    let uuid = credit.turn.request.uuid;
    executor
        .send_credit_with_issue(credit, Arc::new(RejectedCreditIssue))
        .unwrap();
    let report = executor.next_credit_report().await.unwrap();
    assert_eq!(report.uuid, uuid);
    assert!(matches!(
        report.kind,
        CreditReportKind::ExecutionDeliveryFailed(_)
    ));
    assert!(finish_fault_executor(&executor).await.is_err());
    assert!(first_reports.try_recv().is_err());
    assert!(second_reports.try_recv().is_err());
    assert_eq!(executor.local_worker_losses(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn routed_report_names_the_worker_that_executed_the_credit() {
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let labels: Arc<[Arc<str>]> = vec![Arc::from("worker-a"), Arc::from("worker-b")].into();
    let executor = ThreadPerCoreExecutor::new(
        CreditFaultSinkBuilder {
            state: Arc::new(CreditFaultState::default()),
        },
        2,
        clock.clone(),
        anchor,
        Some(labels.clone()),
    )
    .unwrap();
    let mut reports = report_channel(&executor, clock.now_ns());
    for inherited in [None, Some(Arc::from("authored-worker"))] {
        let mut credit = routed(streaming_turn());
        credit.context.report.ingest =
            aiperf_core::request_execution::dispatch::IngestDemand::Snapshot;
        credit.context.metadata.worker_id = inherited.clone();
        let uuid = credit.turn.request.uuid;
        executor.send_credit(credit).unwrap();
        let terminal = loop {
            let report = executor.next_credit_report().await.unwrap();
            if matches!(report.kind, CreditReportKind::CreditReturn(_)) {
                break report;
            }
        };
        assert_eq!(terminal.uuid, uuid);
        let ready = accept_reports(&mut reports, 1).await.pop().unwrap();
        assert_eq!(ready.uuid, uuid);
        let expected = inherited.as_deref().unwrap_or(&labels[terminal.worker]);
        assert_eq!(ready.ingest.unwrap().worker_id.as_deref(), Some(expected));
    }
    executor.seal_reports().await.unwrap();
    executor.shutdown().await.unwrap();
}

/// `cancel_credits` must mark the router as cancelling, not only flip the
/// placement-wide latch. Otherwise a worker that dies while the executor
/// is unwinding a shutdown cancellation is classified as an anomalous
/// loss, because the router never learned a cancellation was in flight.
///
/// Both halves run against the same fixture so the only difference is the
/// `cancel_credits()` call: routing straight through the adapter keeps
/// the worker threads out of it, so the assertion is about the router's
/// classification and nothing else.
#[tokio::test(flavor = "current_thread")]
async fn cancel_credits_marks_the_router_so_a_racing_worker_loss_is_not_anomalous() {
    let uncancelled = fault_executor(Arc::new(CreditFaultState::default()));
    let worker = uncancelled
        .centralized_router
        .route(Uuid::new_v4(), "doomed-session", false, false, None, false)
        .unwrap();
    let baseline = uncancelled.centralized_router.worker_loss(worker).unwrap();
    assert!(
        baseline.anomalous,
        "losing a worker holding a credit outside cancellation is anomalous"
    );
    assert!(finish_fault_executor(&uncancelled).await.is_ok());

    let cancelled = fault_executor(Arc::new(CreditFaultState::default()));
    let worker = cancelled
        .centralized_router
        .route(Uuid::new_v4(), "doomed-session", false, false, None, false)
        .unwrap();
    cancelled.cancel_credits();
    let report = cancelled.centralized_router.worker_loss(worker).unwrap();
    assert!(
        !report.anomalous,
        "cancel_credits must inform the router, so the same loss is expected"
    );
    // The suppressed classification must not suppress the fail-fast: the
    // credit still terminates as a worker-loss return.
    assert_eq!(report.terminal_returns.len(), 1);
    assert!(finish_fault_executor(&cancelled).await.is_ok());
}

#[tokio::test(flavor = "current_thread")]
async fn least_loaded_worker_loss_fails_every_credit_that_worker_owned() {
    // Fail-fast worker-loss divergence
    // (`aiperf_workloads::routing::transitions::worker_loss`), observed
    // end-to-end through the executor rather than only inside
    // that module's own unit tests: every credit the lost
    // worker owned comes back as a terminal failure through the SAME
    // `next_credit_report` pipeline a normal failure uses, never
    // silently rerouted.
    let state = Arc::new(CreditFaultState::default());
    let executor = fault_executor(state.clone());

    // Two turns of the SAME (non-final) session: sticky affinity pins
    // both to the same worker regardless of load.
    let mut first_turn = streaming_turn();
    first_turn.runtime_session_id = "doomed-session".to_string();
    first_turn.request.x_correlation_id = Some("doomed-session".to_string());
    first_turn.request.is_final_turn = false;
    let first_uuid = first_turn.request.uuid;
    let first_started = state.insert(first_uuid, CreditFaultAction::Block);
    executor.send_credit(routed(first_turn)).unwrap();
    first_started.recv().unwrap();

    let mut second_turn = streaming_turn();
    second_turn.runtime_session_id = "doomed-session".to_string();
    second_turn.request.x_correlation_id = Some("doomed-session".to_string());
    second_turn.request.is_final_turn = false;
    let second_uuid = second_turn.request.uuid;
    let second_started = state.insert(second_uuid, CreditFaultAction::Block);
    executor.send_credit(routed(second_turn)).unwrap();
    second_started.recv().unwrap();

    let doomed_worker = if executor.credit_registries[0]
        .borrow()
        .contains_key(&first_uuid)
    {
        0
    } else {
        1
    };
    assert!(
        executor.credit_registries[doomed_worker]
            .borrow()
            .contains_key(&second_uuid),
        "sticky session must keep both turns on the same worker"
    );

    let worker_sender = executor.senders.borrow().as_ref().unwrap()[doomed_worker].clone();
    worker_sender.send(WorkerMessage::PanicWorker).unwrap();

    let failed_thread = executor.threads.borrow_mut().remove(doomed_worker);
    assert!(join_worker_threads(vec![failed_thread]).is_err());
    let mut seen = std::collections::HashSet::new();
    for _ in 0..2 {
        let Poll::Ready(Some(report)) = futures::poll!(executor.next_credit_report()) else {
            panic!("worker-loss recovery must fail every owned credit");
        };
        assert!(matches!(
            report.kind,
            CreditReportKind::ExecutionDeliveryFailed(RequestReportError::TaskPanicked)
        ));
        assert!(
            seen.insert(report.uuid),
            "duplicate terminal for {}",
            report.uuid
        );
    }
    assert_eq!(
        seen,
        std::collections::HashSet::from([first_uuid, second_uuid])
    );
    assert_eq!(executor.inflight[doomed_worker].inflight.get(), 0);
    assert!(
        !executor
            .centralized_router
            .is_worker_registered(doomed_worker),
        "the router must have removed the lost worker"
    );

    // The doomed worker's thread is gone, so its channel is closed; a
    // drain request against it (and thus the overall shutdown) errors.
    assert!(finish_fault_executor(&executor).await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_queued_before_worker_panic_is_not_recovered_twice() {
    let state = Arc::new(CreditFaultState::default());
    let executor = fault_executor(state.clone());
    let mut turn = streaming_turn();
    let uuid = Uuid::new_v4();
    turn.request.uuid = uuid;
    state.insert(uuid, CreditFaultAction::Complete);
    executor.send_credit(routed(turn)).unwrap();
    // Report delivery follows terminal publication on the worker.
    state.report_received.notified().await;
    assert_eq!(
        executor.credit_registries[0]
            .borrow()
            .get(&uuid)
            .map(|lease| lease.current_state()),
        Some(CreditState::TerminalPublished)
    );
    let worker = executor.senders.borrow().as_ref().unwrap()[0].clone();
    worker.send(WorkerMessage::PanicWorker).unwrap();

    let failed_thread = executor.threads.borrow_mut().remove(0);
    assert!(join_worker_threads(vec![failed_thread]).is_err());
    let Poll::Ready(Some(report)) = futures::poll!(executor.next_credit_report()) else {
        panic!("terminal queued before worker panic was not returned");
    };
    assert_eq!(report.uuid, uuid);
    assert!(matches!(
        report.kind,
        CreditReportKind::CreditReturn(outcome) if outcome.result.is_ok()
    ));
    assert!(
        futures::poll!(executor.next_credit_report()).is_pending(),
        "worker exit published a duplicate terminal"
    );
    assert_eq!(executor.inflight[0].inflight.get(), 0);
    assert!(finish_fault_executor(&executor).await.is_err());
}

/// An unexpectedly lost worker thread is COUNTED, so an owner above the
/// placement can report it. Under controller-owned routing this is what
/// becomes the worker group's `WorkerLost` credit event; the controller's
/// own liveness sweep can never see it, because the process holding this
/// thread is still speaking.
///
/// The count is monotonic rather than a drain: reading it twice must not
/// consume it, or a poller and a final sweep would disagree.
#[tokio::test(flavor = "current_thread")]
async fn an_unexpectedly_lost_worker_is_counted_exactly_once() {
    let executor = fault_executor(Arc::new(CreditFaultState::default()));
    assert_eq!(executor.local_worker_losses(), 0);

    let worker = executor.senders.borrow().as_ref().unwrap()[0].clone();
    worker.send(WorkerMessage::PanicWorker).unwrap();
    let failed_thread = executor.threads.borrow_mut().remove(0);
    assert!(join_worker_threads(vec![failed_thread]).is_err());
    // Joining proves the exit notice is queued before this poll applies it.
    assert!(
        futures::poll!(executor.next_credit_report()).is_pending(),
        "a worker exit with nothing in flight must not publish a credit report"
    );

    assert_eq!(executor.local_worker_losses(), 1);
    assert_eq!(
        executor.local_worker_losses(),
        1,
        "the count is monotonic, not a drain"
    );
    assert!(finish_fault_executor(&executor).await.is_err());
}

/// A graceful drain is not a loss: shutting the placement down cleanly must
/// leave the counter at zero, or every ordinary run would report phantom
/// worker losses to the controller at teardown.
#[tokio::test(flavor = "current_thread")]
async fn a_graceful_shutdown_counts_no_worker_loss() {
    let executor = fault_executor(Arc::new(CreditFaultState::default()));
    assert!(
        executor.drain_records(1).is_err(),
        "unsealed extraction is refused"
    );
    finish_fault_executor(&executor).await.unwrap();
    assert_eq!(executor.local_worker_losses(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn graceful_worker_drain_does_not_publish_credit_failure() {
    let executor = fault_executor(Arc::new(CreditFaultState::default()));
    assert!(
        executor.drain_records(1).is_err(),
        "unsealed extraction is refused"
    );
    finish_fault_executor(&executor).await.unwrap();

    assert!(futures::poll!(executor.next_credit_report()).is_pending());
    assert!(
        executor
            .credit_registries
            .iter()
            .all(|registry| registry.borrow().is_empty())
    );
}

#[tokio::test(flavor = "current_thread")]
async fn buffered_terminal_precedes_graceful_exit_without_duplicate_recovery() {
    let state = Arc::new(CreditFaultState::default());
    let executor = fault_executor(state.clone());
    let mut turn = streaming_turn();
    let uuid = Uuid::new_v4();
    turn.request.uuid = uuid;
    let started = state.insert(uuid, CreditFaultAction::Complete);
    executor.send_credit(routed(turn)).unwrap();
    started.recv().unwrap();

    assert!(
        executor.drain_records(1).is_err(),
        "unsealed extraction is refused"
    );
    finish_fault_executor(&executor).await.unwrap();

    let Poll::Ready(Some(report)) = futures::poll!(executor.next_credit_report()) else {
        panic!("terminal buffered before graceful exit was not returned");
    };
    assert_eq!(report.uuid, uuid);
    assert!(matches!(
        report.kind,
        CreditReportKind::CreditReturn(outcome) if outcome.result.is_ok()
    ));
    assert!(
        futures::poll!(executor.next_credit_report()).is_pending(),
        "graceful exit duplicated a terminal buffered before shutdown"
    );
    assert_eq!(executor.inflight[0].inflight.get(), 0);
    assert!(
        executor
            .credit_registries
            .iter()
            .all(|registry| registry.borrow().is_empty())
    );
}

#[test]
fn unexpected_exit_stages_one_recovery_report_per_outstanding_credit() {
    aiperf_core::clock::drive_sim_body(Rc::new(aiperf_core::clock::SimClock::new()), async {
        let (worker_sender, worker_receiver) = mpsc::unbounded_channel();
        let (report_sender, mut report_receiver) = mpsc::unbounded_channel();
        worker_sender
            .send(WorkerMessage::Configure {
                config: MetricsConfig::default(),
                origin_ns: 0,
                reports: Arc::new(report_sender.clone()),
            })
            .unwrap();
        let (return_sender, return_receiver) = mpsc::unbounded_channel();
        let (exit_sender, exit_receiver) = mpsc::unbounded_channel();
        let executor = ThreadPerCoreExecutor::<TestSinkBuilder> {
            senders: RefCell::new(Some(vec![worker_sender])),
            threads: RefCell::new(Vec::new()),
            execution_workers: Vec::new(),
            inflight: vec![WorkerLoad::default()],
            centralized_router: CentralizedRouterAdapter::new(1).unwrap(),
            run_origin_ns: Cell::new(Some(0)),
            submission_sequence: Cell::new(0),
            admission_closed: Cell::new(false),
            reports_sealed: Cell::new(false),
            report_senders: RefCell::new(Some(vec![Arc::new(report_sender)])),
            report_tail_throttled: Arc::new(AtomicBool::new(false)),
            report_registries: vec![RefCell::new(ReportRegistry::default())],
            recovery_report_acks: RefCell::new(Vec::new()),
            worker_exit_seen: vec![Cell::new(false)],
            dimension_sink: TestWorkerSink {
                clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            },
            credit_returns: CreditReturnStream {
                sender: return_sender,
                receiver: RefCell::new(return_receiver),
                exit_receiver: RefCell::new(exit_receiver),
                synthetic_returns: RefCell::new(VecDeque::new()),
                poll_synthetic_first: Cell::new(true),
            },
            credit_registries: vec![RefCell::new(HashMap::new())],
            recovering_workers: vec![Cell::new(RecoveryScope::None)],
            recovery_queue: RefCell::new(VecDeque::with_capacity(1)),
            credit_cancellation: PlacementCancellation::new(),
            lost_workers: Cell::new(0),
        };
        let mut expected = std::collections::BTreeSet::new();
        for _ in 0..7 {
            let mut turn = streaming_turn();
            turn.request.uuid = Uuid::new_v4();
            expected.insert(turn.request.uuid);
            executor.send_credit(routed(turn)).unwrap();
        }
        assert_eq!(executor.credit_registries[0].borrow().len(), 7);
        drop(worker_receiver);
        exit_sender
            .send(WorkerExitNotice {
                worker: 0,
                reason: WorkerExitReason::Unexpected,
            })
            .unwrap();

        let mut recovered = std::collections::BTreeSet::new();
        for _ in 0..7 {
            let report = executor.next_credit_report().await.unwrap();
            assert!(matches!(
                report.kind,
                CreditReportKind::ExecutionDeliveryFailed(RequestReportError::TaskPanicked)
            ));
            assert!(recovered.insert(report.uuid), "credit recovered twice");
        }
        assert_eq!(recovered, expected);
        let mut failed_reports = std::collections::BTreeSet::new();
        for _ in 0..expected.len() {
            let delivery = report_receiver.recv().await.unwrap();
            assert!(delivery.result.is_err());
            assert!(
                failed_reports.insert(delivery.uuid),
                "report recovered twice"
            );
            delivery
                .accepted
                .send(
                    delivery
                        .result
                        .as_ref()
                        .map(|ready| ready.receipt)
                        .map_err(Clone::clone),
                )
                .unwrap();
        }
        assert_eq!(failed_reports, expected);
        assert!(report_receiver.try_recv().is_err());
        assert!(
            RequestExecutor::finish_reports(&executor).await.is_err(),
            "reconciled worker loss remains a reporting failure"
        );
        assert!(executor.recovery_report_acks.borrow().is_empty());
        let reports = executor.report_registries[0].borrow();
        assert_eq!(reports.leases.len(), expected.len());
        assert!(reports.leases.values().all(|lease| {
            lease.delivery.load(Ordering::Acquire) == 3
                && matches!(lease.failure.get(), Some(RequestReportError::TaskPanicked))
        }));
        assert!(executor.credit_registries[0].borrow().is_empty());
        assert!(executor.recovery_queue.borrow().is_empty());
        assert_eq!(executor.recovering_workers[0].get(), RecoveryScope::None);
        assert_eq!(executor.inflight[0].inflight.get(), 0);
    });
}

#[tokio::test(flavor = "current_thread")]
async fn worker_sink_accepts_non_native_request_observer() {
    let sink = TestWorkerSink {
        clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
    };
    let observer = RecordingObserver::default();

    let turn = streaming_turn();
    observer.on_arrival(turn.request.uuid, 0, 1, 4);
    let mut pending = PendingRequestReport::new(
        turn.request.uuid,
        measured_context().report,
        control_policy(),
    );
    let result = sink
        .dispatch_collect(turn, &observer, &|_| {}, &mut pending)
        .await
        .unwrap();

    assert_eq!(
        observer.events.borrow().as_slice(),
        ["arrival", "admit", "token"]
    );
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert!(pending.control.is_some());
}

#[derive(Clone)]
struct StreamingEndpointTableFactory {
    registry: EndpointRegistry,
    url: String,
}

impl PreparedEndpointTableFactory for StreamingEndpointTableFactory {
    fn prepare_worker(&self) -> Result<PreparedEndpointTable> {
        let endpoint = self.registry.prepare(
            &EndpointId::new("chat")?,
            RawEndpointConfig {
                urls: vec![self.url.clone()],
                streaming: true,
                use_server_token_count: true,
                ..RawEndpointConfig::default()
            },
        )?;
        let mut table = PreparedEndpointTable::new();
        assert_eq!(table.push(endpoint)?, EndpointKey::from_index(0));
        Ok(table)
    }
}

struct ResponseCollector {
    sender: RefCell<mpsc::UnboundedSender<ParsedResponse>>,
}

impl TurnResponseObserver for ResponseCollector {
    fn poll_ready(&self, _context: &mut TaskContext<'_>) -> Poll<Result<()>> {
        // The lane is unbounded, so a frame is always acceptable.
        Poll::Ready(Ok(()))
    }

    fn start_send(&self, response: ParsedResponse) -> Result<()> {
        self.sender
            .borrow()
            .send(response)
            .map_err(|_| anyhow!("fixture response consumer closed"))
    }
}

fn streaming_backend(
    address: std::net::SocketAddr,
) -> (
    Rc<dyn RequestExecutor>,
    mpsc::UnboundedReceiver<RequestReportDelivery>,
) {
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let url = format!("http://{address}");
    let table_factory = Arc::new(StreamingEndpointTableFactory {
        registry: EndpointRegistry::builtin().unwrap(),
        url: url.clone(),
    });
    let backend = HttpExecutionFactory
        .build(ExecutionBackendConfig {
            workers: 2,
            coordinator_clock: clock.clone(),
            real_clock_anchor: anchor,
            base_urls: vec![url],
            model: "fixture-model".to_string(),
            transport: ExecutionTransportPolicy::default(),
            prepared_endpoints: Some(table_factory),
            credit_materializer: None,
            virtual_worker_width: None,
            worker_labels: None,
            token_accounting: None,
            content_server_base: None,
        })
        .unwrap();
    let origin_ns = clock.now_ns();
    backend.set_run_origin(origin_ns).unwrap();
    let receiver = report_channel(backend.as_ref(), origin_ns);
    (backend, receiver)
}

fn streaming_turn() -> PreparedTurn {
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "evaluation-unit".to_owned(),
        responses_continuation_keys: None,
        request: Request {
            uuid: Uuid::new_v4(),
            input_length: 1,
            max_output_tokens: 4,
            prompt_text: None,
            body: Some(aiperf_core::segment_store::body_plan::RequestBody::Value(
                Box::new(serde_json::json!({
                    "model": "fixture-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 4,
                    "stream": true,
                    "stream_options": {"include_usage": true}
                })),
            )),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: Some("evaluation-unit".to_string()),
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
        model: "fixture-model".to_string(),
        endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").unwrap(),
        }),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

struct FirstResponseObserver {
    observed: Arc<Notify>,
}

impl TurnResponseObserver for FirstResponseObserver {
    fn poll_ready(&self, _context: &mut TaskContext<'_>) -> Poll<Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&self, _response: ParsedResponse) -> Result<()> {
        self.observed.notify_one();
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn thread_per_core_placement_forwards_live_normalized_sse_frames() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server_sent_terminal = Arc::new(AtomicBool::new(false));
    let server_terminal = server_sent_terminal.clone();
    let first_observed = Arc::new(Notify::new());
    let server_first_observed = first_observed.clone();
    let release_burst = Arc::new(Notify::new());
    let server_release_burst = release_burst.clone();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = vec![0_u8; 16 * 1024];
        let _ = socket.read(&mut request).await.unwrap();
        let first = "data: {\"id\":\"response\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"}}]}\n\n";
        let mut terminal = String::new();
        for index in 0..300 {
            let finish_reason = if index == 299 { "\"stop\"" } else { "null" };
            terminal.push_str(&format!(
                "data: {{\"id\":\"response\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"x\"}},\"finish_reason\":{finish_reason}}}]}}\n\n"
            ));
        }
        terminal.push_str(
            "data: {\"id\":\"response\",\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":300}}\n\ndata: [DONE]\n\n",
        );
        let headers = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            first.len() + terminal.len(),
        );
        socket.write_all(headers.as_bytes()).await.unwrap();
        socket.write_all(first.as_bytes()).await.unwrap();
        socket.flush().await.unwrap();
        server_first_observed.notified().await;
        server_terminal.store(true, Ordering::SeqCst);
        socket.write_all(terminal.as_bytes()).await.unwrap();
        socket.flush().await.unwrap();
        server_release_burst.notify_one();
    });

    let (backend, mut reports) = streaming_backend(address);
    assert!(backend.supports_response_streaming());
    let turn = streaming_turn();
    let (response_tx, mut response_rx) = mpsc::unbounded_channel();
    let responses = ResponseCollector {
        sender: RefCell::new(response_tx),
    };
    let collected = Arc::new(Mutex::new(Vec::new()));
    let collected_for_task = collected.clone();
    let saw_frame_before_terminal = Arc::new(AtomicBool::new(false));
    let saw_frame_for_task = saw_frame_before_terminal.clone();
    let consumer = tokio::spawn(async move {
        let mut count = 0_usize;
        while let Some(response) = response_rx.recv().await {
            count += 1;
            if count == 1 {
                saw_frame_for_task.store(
                    !server_sent_terminal.load(Ordering::SeqCst),
                    Ordering::SeqCst,
                );
                first_observed.notify_one();
            } else if count == 2 {
                release_burst.notified().await;
            }
            collected_for_task.lock().unwrap().push(response);
        }
    });
    let first_tokens = Cell::new(0_usize);
    let outcome = backend
        .execute_measured_streaming(
            turn,
            measured_context(),
            &|_| first_tokens.set(first_tokens.get() + 1),
            &responses,
        )
        .await
        .unwrap();
    drop(responses);
    consumer.await.unwrap();
    assert_eq!(
        outcome.result.unwrap().outcome.response_text,
        format!("hel{}", "x".repeat(300))
    );
    assert_eq!(first_tokens.get(), 1);
    assert_eq!(collected.lock().unwrap().len(), 301);
    assert!(
        saw_frame_before_terminal.load(Ordering::SeqCst),
        "cross-thread placement buffered SSE until terminal"
    );
    let (sealed, ready) = tokio::join!(backend.seal_reports(), accept_reports(&mut reports, 1));
    sealed.unwrap();
    assert_eq!(ready.len(), 1);
    backend.shutdown().await.unwrap();
    server.await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_placement_dispatch_cancels_the_worker_transport() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (closed_tx, closed_rx) = oneshot::channel();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = vec![0_u8; 16 * 1024];
        let _ = socket.read(&mut request).await.unwrap();
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\ndata: {\"id\":\"response\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"}}]}\n\n",
            )
            .await
            .unwrap();
        socket.flush().await.unwrap();
        let mut probe = [0_u8; 1024];
        let closed = loop {
            match socket.read(&mut probe).await {
                Ok(0) | Err(_) => break true,
                Ok(_) => continue,
            }
        };
        let _ = closed_tx.send(closed);
    });

    let (backend, mut reports) = streaming_backend(address);
    let first_response = Arc::new(Notify::new());
    let responses = FirstResponseObserver {
        observed: first_response.clone(),
    };
    {
        let dispatch = backend.execute_measured_streaming(
            streaming_turn(),
            measured_context(),
            &|_| {},
            &responses,
        );
        tokio::pin!(dispatch);
        tokio::select! {
            biased;
            result = &mut dispatch => panic!("infinite SSE dispatch terminated before cancellation: {result:?}"),
            () = first_response.notified() => {}
        }
    }

    // Worker report acceptance and the socket's EOF have independent wakeups.
    // Poll both while sealing, without racing the OS thread against a yield budget.
    let (sealed, ready, worker_closed_socket) = tokio::join!(
        backend.seal_reports(),
        accept_reports(&mut reports, 1),
        closed_rx,
    );
    sealed.unwrap();
    assert_eq!(ready.len(), 1);
    assert_eq!(
        worker_closed_socket.ok(),
        Some(true),
        "dropping coordinator dispatch did not cancel the worker HTTP request"
    );
    backend.shutdown().await.unwrap();
    server.await.unwrap();
}

async fn paired_processor_failure(fails_execution_worker: bool) {
    use crate::capture::execute::capture_service::RunCapturePolicy;
    use crate::kernel::output_worker::OutputWorker;
    use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
    use {
        crate::capture::execute::capture::CapturePhaseProcessor,
        crate::capture::execute::capture::RunCapture,
    };
    use {
        crate::capture::execute::capture_service::processors::ProcessorSet,
        crate::capture::execute::capture_service::processors::WorkerCaptureRecipe,
    };

    let policy = RunCapturePolicy {
        is_raw_enabled: false,
        needs_live_record: true,
        needs_adaptive_record: true,
        is_exact_fold: true,
        drops_agentic_overflow_records: true,
    };
    let capture = || {
        Rc::new(RunCapture::from_policy(
            Rc::new(aiperf_core::clock::SimClock::new()),
            1_000,
            MetricsConfig::default(),
            policy,
            Rc::new(aiperf_core::model::distributed::issuance::DirectIssuanceAuthority::new()),
            HashMap::new(),
        ))
    };
    let uuid = Uuid::from_u128(42);
    let turn = super::materialized_turn(uuid);
    let coordinator = capture();
    let credit = turn.to_issued_credit(7, 1_010, None);
    CapturePhaseProcessor {
        capture: coordinator.clone(),
        phase: aiperf_core::model::metrics::Phase::Profiling,
        identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
            phase_index: 0,
            authored_phase_index: Some(0),
            phase_name: "profiling".into(),
            phase_kind: aiperf_workloads::timing::PhaseKind::Profiling,
            profiling_index: Some(0),
        },
        has_credit_timestamp: true,
        fanout: None,
    }
    .on_issue(&credit);
    let issue = coordinator.issue(&turn);
    let context = capture().begin(&turn);
    let output = OutputWorker::start_for_clock(true).unwrap();
    let processors = ProcessorSet::spawn(
        (0..2)
            .map(|worker| {
                (
                    format!("aiperf-credit-fault-{worker}-records"),
                    WorkerCaptureRecipe {
                        anchor: RealClockAnchor::now(),
                        origin_ns: 1_000,
                        metrics_config: MetricsConfig::default(),
                        policy,
                        lane_paths: Default::default(),
                        output: output.handle(),
                        selected: None,
                        profile_contract:
                            aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                        worker_label: Arc::from(format!("processor-{worker}")),
                        prefix_cache_lookup: None,
                        live: None,
                        accuracy_associations: None,
                        forwarded: None,
                    },
                )
            })
            .collect(),
    )
    .unwrap();
    let custody = processors.issue(issue).unwrap();
    let sibling_uuid = Uuid::from_u128(43);
    let sibling_turn = super::materialized_turn(sibling_uuid);
    let sibling_credit = sibling_turn.to_issued_credit(8, 1_020, None);
    let sibling_phase = CapturePhaseProcessor {
        capture: coordinator.clone(),
        phase: aiperf_core::model::metrics::Phase::Profiling,
        identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
            phase_index: 0,
            authored_phase_index: Some(0),
            phase_name: "profiling".into(),
            phase_kind: aiperf_workloads::timing::PhaseKind::Profiling,
            profiling_index: Some(0),
        },
        has_credit_timestamp: true,
        fanout: None,
    };
    sibling_phase.on_issue(&sibling_credit);
    let sibling_custody = processors.issue(coordinator.issue(&sibling_turn)).unwrap();
    let sibling_context = capture().begin(&sibling_turn);
    let delivered: Vec<_> = (0..2).map(|_| Arc::new(Notify::new())).collect();
    let counts: Vec<_> = (0..2).map(|_| Arc::new(AtomicUsize::new(0))).collect();
    let destinations = processors
        .destinations()
        .into_iter()
        .enumerate()
        .map(|(worker, inner)| {
            Arc::new(ObservedProcessorDestination {
                inner,
                delivered: delivered[worker].clone(),
                count: counts[worker].clone(),
            }) as Arc<dyn RequestReportDestination>
        })
        .collect();
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let state = Arc::new(CreditFaultState::default());
    let blocked = fails_execution_worker.then(|| state.insert(uuid, CreditFaultAction::Block));
    let executor =
        ThreadPerCoreExecutor::new(CreditFaultSinkBuilder { state }, 2, clock, anchor, None)
            .unwrap();
    executor.set_run_origin(1_000).unwrap();
    executor
        .configure_worker_measurement(MetricsConfig::default(), 1_000, destinations)
        .unwrap();
    let mut prepared = streaming_turn();
    prepared.request.uuid = uuid;
    executor
        .send_credit_with_issue(
            RoutedCredit {
                turn: prepared,
                context,
                cancellation: CreditCancellation::none(),
                responses: CreditResponses::none(),
            },
            custody.clone(),
        )
        .unwrap();
    let mut sibling_prepared = streaming_turn();
    sibling_prepared.request.uuid = sibling_uuid;
    sibling_prepared.runtime_session_id = "sibling-session".into();
    executor
        .send_credit_with_issue(
            RoutedCredit {
                turn: sibling_prepared,
                context: sibling_context,
                cancellation: CreditCancellation::none(),
                responses: CreditResponses::none(),
            },
            sibling_custody.clone(),
        )
        .unwrap();
    let mut worker = blocked.map(|started| {
        started.recv().unwrap();
        executor
            .report_registries
            .iter()
            .position(|registry| registry.borrow().leases.contains_key(&uuid))
            .unwrap()
    });
    let mut sibling_worker = None;
    while worker.is_none() || sibling_worker.is_none() {
        let report = executor.next_credit_report().await.unwrap();
        if let CreditReportKind::CreditReturn(outcome) = report.kind {
            if report.uuid == uuid {
                worker = Some(report.worker);
            } else {
                assert_eq!(report.uuid, sibling_uuid);
                sibling_worker = Some(report.worker);
                assert!(
                    processors
                        .disposition(
                            &sibling_custody,
                            crate::capture::execute::capture::RecordDisposition {
                                credit: sibling_credit.clone(),
                                outcome: outcome.result.unwrap().outcome,
                                phase: sibling_phase.phase,
                                identity: sibling_phase.identity.clone(),
                                has_credit_timestamp: true,
                                settlement: Some(outcome.settlement),
                                control: Some(outcome.control),
                                retry_of: None,
                            },
                        )
                        .unwrap()
                        .is_none()
                );
            }
        }
    }
    let worker = worker.unwrap();
    let sibling_worker = sibling_worker.unwrap();
    assert_ne!(worker, sibling_worker);
    if !fails_execution_worker {
        delivered[worker].notified().await;
    }
    delivered[sibling_worker].notified().await;
    // Keep the sibling lease after registry pruning so the final report
    // barrier can prove its successful receipt survives the other failure.
    let sibling_lease = executor.report_registries[sibling_worker]
        .borrow()
        .leases
        .get(&sibling_uuid)
        .unwrap()
        .clone();
    let (reply, receive) = oneshot::channel();
    let sibling_sender = executor.senders.borrow().as_ref().unwrap()[sibling_worker].clone();
    sibling_sender
        .send(WorkerMessage::FinishReports {
            cohort: executor.submission_sequence.get(),
            reply,
        })
        .unwrap();
    drop(sibling_sender);
    let mut failures = output.handle().failures();
    tokio::select! {
        result = receive => result.unwrap().unwrap(),
        result = failures.wait_for(|failure| failure.is_some()) => {
            let failure = result.unwrap().clone();
            processors.panic_for_test(worker);
            processors.panic_for_test(sibling_worker);
            let _ = executor.seal_reports().await;
            let _ = executor.shutdown().await;
            let _ = processors.join();
            let _ = output.shutdown().await;
            panic!("processor failed before sibling acknowledgement: {failure:?}");
        }
    }
    assert_eq!(sibling_lease.delivery.load(Ordering::SeqCst), 2);
    assert!(sibling_lease.failure.get().is_none());
    if fails_execution_worker {
        assert_eq!(counts[worker].load(Ordering::SeqCst), 0);
        let lease = executor.report_registries[worker]
            .borrow()
            .leases
            .get(&uuid)
            .unwrap()
            .clone();
        assert_eq!(lease.delivery.load(Ordering::SeqCst), 0);
        let sender = executor.senders.borrow().as_ref().unwrap()[worker].clone();
        sender.send(WorkerMessage::PanicWorker).unwrap();
        drop(sender);
        let failed_thread = executor.threads.borrow_mut().remove(worker);
        assert!(join_worker_threads(vec![failed_thread]).is_err());
        let report = executor.next_credit_report().await.unwrap();
        assert_eq!(report.uuid, uuid);
        assert_eq!(report.worker, worker);
        assert!(matches!(
            report.kind,
            CreditReportKind::ExecutionDeliveryFailed(RequestReportError::TaskPanicked)
        ));
        delivered[worker].notified().await;
        executor
            .finish_recovered_reports(executor.submission_sequence.get())
            .await;
        assert_eq!(lease.delivery.load(Ordering::SeqCst), 3);
        assert_eq!(lease.failure.get(), Some(&RequestReportError::TaskPanicked));
        // Recovery's failed report does not terminate the processor intake.
        // The coordinator can still settle the issue before its failed seal.
        assert!(processors.discard(&custody, uuid).unwrap());
    } else {
        // The FIFO places the panic behind the accepted report. No disposition
        // is sent, so capture retains its acknowledgement until it unwinds.
        processors.panic_for_test(worker);
    }
    let sealed = executor.seal_reports().await.unwrap_err();
    assert!(format!("{sealed:#}").contains("TaskPanicked"));
    {
        let registry = executor.report_registries[worker].borrow();
        let lease = registry.leases.get(&uuid).unwrap();
        assert_eq!(lease.delivery.load(Ordering::SeqCst), 3);
        assert_eq!(lease.failure.get(), Some(&RequestReportError::TaskPanicked));
    }
    executor.recover_worker_reports(worker);
    assert!(executor.recovery_report_acks.borrow().is_empty());
    assert_eq!(counts[worker].load(Ordering::SeqCst), 1);
    executor.recover_worker_reports(sibling_worker);
    assert!(executor.recovery_report_acks.borrow().is_empty());
    assert_eq!(sibling_lease.delivery.load(Ordering::SeqCst), 2);
    assert!(sibling_lease.failure.get().is_none());
    assert_eq!(counts[sibling_worker].load(Ordering::SeqCst), 1);
    assert_eq!(
        executor.local_worker_losses(),
        u64::from(fails_execution_worker)
    );
    assert!(futures::poll!(executor.next_credit_report()).is_pending());
    if fails_execution_worker {
        // The failed thread was already joined to establish its exit notice.
        executor.shutdown().await.unwrap();
        let sealed = processors.begin_seal().unwrap().await.err().unwrap();
        assert!(
            sealed
                .to_string()
                .contains(&RequestReportError::TaskPanicked.to_string())
        );
    } else {
        assert!(!executor.threads.borrow()[worker].is_finished());
        executor.shutdown().await.unwrap();
    }
    assert!(processors.join().is_err());
    assert!(output.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn phase_cancel_through_gated_processors_preserves_overlapping_records() {
    use crate::capture::execute::capture_service::RunCapturePolicy;
    use crate::capture::execute::capture_service::processors::WorkerCaptureRecipe;
    use crate::kernel::output_worker::OutputWorker;
    use {
        crate::capture::execute::capture::CapturePhaseProcessor,
        crate::capture::execute::capture::ConfiguredDispatcher,
        crate::capture::execute::capture::RunCapture,
    };
    use {
        aiperf_workloads::scheduling::scheduled::CreditReturnDemux,
        aiperf_workloads::scheduling::scheduled::ScheduledRuntime,
        aiperf_workloads::scheduling::scheduled::TurnCreditTransport,
    };

    let inventory = thread_inventory::ThreadInventory::default();
    inventory.observe_future(tokio::task::LocalSet::new()
        .run_until(async {
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
            let origin = clock.now_ns();
            let state = Arc::new(CreditFaultState::default());
            let executor = Rc::new(
                ThreadPerCoreExecutor::new(
                    CreditFaultSinkBuilder { state: state.clone() },
                    2,
                    clock.clone(),
                    anchor,
                    None,
                )
                .unwrap(),
            );
            executor.set_run_origin(origin).unwrap();
            let policy = RunCapturePolicy {
                is_raw_enabled: false,
                needs_live_record: true,
                needs_adaptive_record: true,
                is_exact_fold: false,
                drops_agentic_overflow_records: true,
            };
            let capture = Rc::new(RunCapture::from_policy(
                clock.clone(),
                origin,
                MetricsConfig::default(),
                policy,
                Rc::new(aiperf_core::model::distributed::issuance::DirectIssuanceAuthority::new()),
                HashMap::new(),
            ));
            let output = OutputWorker::start_for_clock(true).unwrap();
            let dispatcher = Rc::new(ConfiguredDispatcher::new(
                executor.clone(),
                "model".into(),
                capture.clone(),
            ));
            dispatcher.reports.configure_processors(
                (0..2).map(|worker| (
                    format!("aiperf-phase-cancel-{worker}-records"),
                    WorkerCaptureRecipe {
                        anchor,
                        origin_ns: origin,
                        metrics_config: MetricsConfig::default(),
                        policy,
                        lane_paths: Default::default(),
                        output: output.handle(),
                        selected: None,
                        profile_contract: aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                        worker_label: Arc::from(format!("processor-{worker}")),
                        prefix_cache_lookup: None,
                        live: None,
                        accuracy_associations: None,
                        forwarded: None,
                    },
                )).collect(),
            ).unwrap();
            // Every issue, report and disposition must wait behind these
            // FIFO gates while scheduler-side phase cancellation settles.
            let releases: Vec<_> = (0..2)
                .map(|worker| dispatcher.reports.gate_processor_intake_for_test(worker))
                .collect();
            let returns = CreditReturnDemux::new(dispatcher.clone());
            let phase = |index, name: &str| {
                let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
                    clock.clone(),
                    origin,
                    dispatcher.clone(),
                    aiperf_workloads::timing::StopConfig::default(),
                    true,
                    aiperf_workloads::timing::cancellation::Phase::Profiling,
                );
                runtime.add_record_processor(Rc::new(CapturePhaseProcessor {
                    capture: capture.clone(),
                    phase: aiperf_core::model::metrics::Phase::Profiling,
                    identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
                        phase_index: index,
                        authored_phase_index: Some(index),
                        phase_name: name.into(),
                        phase_kind: aiperf_workloads::timing::PhaseKind::Profiling,
                        profiling_index: Some(index),
                    },
                    has_credit_timestamp: true,
                    fanout: None,
                }));
                runtime.enable_credit_dispatch().unwrap();
                returns.attach(runtime.clone());
                runtime
            };
            let predecessor = phase(0, "predecessor");
            let successor = phase(1, "successor");
            let issue = |runtime: &Rc<ScheduledRuntime>, id, action| {
                let uuid = Uuid::from_u128(id);
                let mut turn = super::materialized_turn(uuid);
                turn.x_correlation_id = format!("session-{id}");
                turn.request_correlation_id = turn.x_correlation_id.clone();
                let started = state.insert(uuid, action);
                let (settled, receive) = oneshot::channel();
                assert!(runtime.issue_turn(turn, 0, None, Box::new(move |_, outcome| {
                    Box::pin(async move { let _ = settled.send(outcome.terminal); })
                })));
                (started, receive)
            };
            let (started, abandoned) = issue(&predecessor, 101, CreditFaultAction::Block);
            let (spared_started, mut spared) = issue(&successor, 102, CreditFaultAction::Block);
            started.recv().unwrap();
            spared_started.recv().unwrap();
            predecessor.cancel_outstanding_credits();
            assert_eq!(abandoned.await.unwrap(), ReplayTerminalStatus::Canceled);
            assert!(!executor.credit_cancellation.cancelled.load(Ordering::Acquire));
            let (_, completed) = issue(&successor, 103, CreditFaultAction::Complete);
            assert_eq!(completed.await.unwrap(), ReplayTerminalStatus::Completed);
            // Many successful terminals must each clear coordinator residue, not
            // only the cancelled overlap.
            let many_ids: Vec<u128> = (1000..1032).collect();
            let mut many = Vec::new();
            for id in &many_ids {
                many.push(issue(&successor, *id, CreditFaultAction::Complete).1);
            }
            for receive in many {
                assert_eq!(receive.await.unwrap(), ReplayTerminalStatus::Completed);
            }
            assert!(matches!(spared.try_recv(), Err(oneshot::error::TryRecvError::Empty)));
            TurnCreditTransport::cancel_credits(dispatcher.as_ref());
            assert_eq!(spared.await.unwrap(), ReplayTerminalStatus::Canceled);
            returns.detach(&predecessor);
            returns.detach(&successor);
            for release in releases {
                release.send(()).unwrap();
            }
            dispatcher.reports.seal_reports().await.unwrap();
            executor.transfer_records(clock.now_ns()).unwrap();
            let outcomes = dispatcher.reports.seal_processors().await.unwrap();
            executor.shutdown().await.unwrap();
            dispatcher.reports.join_processors().await.unwrap();
            assert!(capture.context_overflow.borrow().is_empty(), "processor terminals must not leave coordinator context-overflow residue");
            {
                // Error return (no coordinator control slot) still clears the entry.
                use {aiperf_core::model::exchange::dispatch::TurnRecordProcessor};
                let uuid = Uuid::from_u128(9000);
                let turn = super::materialized_turn(uuid);
                let credit = turn.to_issued_credit(7, 1_010, None);
                let orphan = CapturePhaseProcessor {
                    capture: capture.clone(),
                    phase: aiperf_core::model::metrics::Phase::Profiling,
                    identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
                        phase_index: 1,
                        authored_phase_index: Some(1),
                        phase_name: "successor".into(),
                        phase_kind: aiperf_workloads::timing::PhaseKind::Profiling,
                        profiling_index: Some(1),
                    },
                    has_credit_timestamp: true,
                    fanout: None,
                };
                capture.context_overflow.borrow_mut().insert(uuid, true);
                let orphan_outcome = TurnDispatchOutcome {
                    completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                    chat_capture: None,
                    start_ns: 0,
                    end_ns: 0,
                    last_content_ns: None,
                    terminal: ReplayTerminalStatus::Completed,
                    response_text: String::new(),
                    model_response: ModelResponseMetadata::default(),
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: aiperf_core::model::exchange::measure::RequestTrace::default(),
                };
                assert!(orphan.process(&credit, &orphan_outcome).await.is_err());
                assert!(capture.context_overflow.borrow().is_empty(), "error-return terminals must clear coordinator context-overflow residue");
            }
            output.shutdown().await.unwrap();
            let mut records = Vec::new();
            for outcome in outcomes {
                let crate::capture::execute::capture_service::processors::ShardRecords::Retained(rows) = outcome.records else {
                    panic!("retained processor recipe must preserve raw records");
                };
                records.extend(rows);
            }
            records.sort_by_key(|row| row.uuid);
            // Phase cancellation discards only its own request. Placement
            // cancellation preserves the overlapping measured canceled row.
            let mut expected = vec![Uuid::from_u128(102), Uuid::from_u128(103)];
            expected.extend(many_ids.iter().map(|id| Uuid::from_u128(*id)));
            assert_eq!(records.iter().map(|row| row.uuid).collect::<Vec<_>>(), expected);
            assert!(records[0].ingest.canceled);
            assert!(!records[1].ingest.canceled);
            for record in records {
                assert_eq!(record.ingest.phase_name.as_deref(), Some("successor"));
                assert!(record.ingest.error_details.is_none());
            }
        }))
        .await;
    assert_paired_thread_inventory(&inventory);
}

#[test]
fn report_tail_budget_pauses_admission_and_reopens_below_it() {
    let reports = Rc::new(WorkerReports::default());
    // Before measurement is configured the worker accepts no commands, so the
    // budget must not gate configuration itself.
    assert!(reports.has_tail_capacity());
    reports.accepting.set(true);
    assert!(reports.has_tail_capacity());

    reports.pending_bytes.set(REPORT_TAIL_BUDGET_BYTES - 1);
    assert!(reports.has_tail_capacity());

    reports.pending_bytes.set(REPORT_TAIL_BUDGET_BYTES);
    assert!(
        !reports.has_tail_capacity(),
        "admission must pause at the report-tail budget"
    );

    // A processor acknowledgement releases bytes and reopens admission.
    reports.pending_bytes.set(0);
    assert!(reports.has_tail_capacity());

    // Sealing and shutdown still make progress even with a full tail.
    reports.pending_bytes.set(REPORT_TAIL_BUDGET_BYTES);
    reports.sealed.set(true);
    assert!(reports.has_tail_capacity());
    reports.sealed.set(false);
    reports.accepting.set(false);
    assert!(reports.has_tail_capacity());
}

#[test]
fn report_tail_throttle_is_disclosed_once_per_worker() {
    let reports = Rc::new(WorkerReports::default());
    assert!(!reports.tail_throttled.get());
    reports.note_tail_throttle();
    assert!(reports.tail_throttled.get());
    // A second crossing does not re-log.
    reports.note_tail_throttle();
    assert!(reports.tail_throttled.get());
}
