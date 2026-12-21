// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decoded conversations through the real production assembly and sticky HTTP transport.

use super::streaming_inventory::{DEADLINE, Fixture, GraphOrderEvent, SourceProbe};
use std::{
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

use aiperf_engine::runtime::extensions::AIPerfRegistry;
use async_trait::async_trait;
use serde_json::{Value, json, value::RawValue};

use aiperf_workloads::streaming::formats::streaming_dynamo::StreamingDynamoFormatFactory;
use aiperf_workloads::streaming::{
    action::{ActionExecutionEvent, ActionTerminalDisposition},
    failure::StreamFormatError,
    format::{
        DecodeBatchBudget, DecodeStep, DecoderCheckpoint, DecoderResumeState, FormatEventSink,
        FormatSealReceipt, StreamingDatasetFormat, StreamingDatasetFormatFactory,
        StreamingFormatDescriptor, StreamingFormatPrepareContext, StreamingPartitionDecoder,
        ValidatedStreamingFormatConfig,
    },
    identity::SessionCausalFrontier,
    session::{
        DatasetActionSink, SessionCoordinatorError, SessionSealReceipt, StreamingSessionCoordinator,
    },
    source::{AcquiredPartition, SourceFrontier, SourceSeal, StreamingSourceDescriptor},
    unit::{
        ConversationTurnFragment, DatasetActionV1, ExecutableDatasetAction, GraphEdgeFragment,
        GraphNodeFragment, SessionMutationV1, StreamingSessionFragment,
    },
};

static FORMAT: LazyLock<StreamingFormatDescriptor> = LazyLock::new(|| StreamingFormatDescriptor {
    id: "inventory_conversation",
    has_event_time: true,
    has_stable_record_ids: true,
    ..StreamingDynamoFormatFactory::for_replay()
        .descriptor()
        .clone()
});

#[derive(Debug)]
struct ConversationFormatFactory {
    agent_graph: bool,
    ordered_graph: bool,
    stock_probe: Option<Arc<SourceProbe>>,
}

static SEAL_FORMAT: LazyLock<StreamingFormatDescriptor> =
    LazyLock::new(|| StreamingFormatDescriptor {
        id: "inventory_seal_conversation",
        has_event_time: false,
        has_stable_record_ids: false,
        ..FORMAT.clone()
    });

static GRAPH_FORMAT: LazyLock<StreamingFormatDescriptor> =
    LazyLock::new(|| StreamingFormatDescriptor {
        id: "inventory_agent_graph",
        ..FORMAT.clone()
    });

static ORDERED_GRAPH_FORMAT: LazyLock<StreamingFormatDescriptor> =
    LazyLock::new(|| StreamingFormatDescriptor {
        id: "inventory_agent_graph_successors",
        ..FORMAT.clone()
    });

impl StreamingDatasetFormatFactory for ConversationFormatFactory {
    fn descriptor(&self) -> &'static StreamingFormatDescriptor {
        if self.stock_probe.is_some() {
            &SEAL_FORMAT
        } else if self.ordered_graph {
            &ORDERED_GRAPH_FORMAT
        } else if self.agent_graph {
            &GRAPH_FORMAT
        } else {
            &FORMAT
        }
    }
    fn validate(
        &self,
        authored: &RawValue,
        source: &StreamingSourceDescriptor,
    ) -> Result<Box<dyn ValidatedStreamingFormatConfig>, StreamFormatError> {
        StreamingDynamoFormatFactory::for_replay().validate(authored, source)
    }
    fn prepare(
        &self,
        config: Box<dyn ValidatedStreamingFormatConfig>,
        context: &StreamingFormatPrepareContext,
    ) -> Result<Box<dyn StreamingDatasetFormat>, StreamFormatError> {
        if let Some(probe) = &self.stock_probe {
            let mut budgets = probe.budgets.lock().unwrap();
            budgets.insert("fragments", context.fragment_budget.clone());
            budgets.insert(
                "acquired-memory",
                context.acquisition_budget.memory_budget().clone(),
            );
            budgets.insert(
                "acquired-disk",
                context.acquisition_budget.disk_budget().clone(),
            );
        }
        Ok(Box::new(ConversationFormat {
            inner: StreamingDynamoFormatFactory::for_replay().prepare(config, context)?,
            agent_graph: self.agent_graph,
            ordered_graph: self.ordered_graph,
            descriptor: self.descriptor(),
        }))
    }
}

struct ConversationFormat {
    inner: Box<dyn StreamingDatasetFormat>,
    agent_graph: bool,
    ordered_graph: bool,
    descriptor: &'static StreamingFormatDescriptor,
}

#[async_trait(?Send)]
impl StreamingDatasetFormat for ConversationFormat {
    fn descriptor(&self) -> &'static StreamingFormatDescriptor {
        self.descriptor
    }
    async fn begin_partition(
        &mut self,
        partition: AcquiredPartition,
        resume: Option<DecoderCheckpoint>,
    ) -> Result<Box<dyn StreamingPartitionDecoder>, StreamFormatError> {
        Ok(Box::new(ConversationDecoder {
            inner: self.inner.begin_partition(partition, resume).await?,
            agent_graph: self.agent_graph,
            ordered_graph: self.ordered_graph,
            next_ordinal: 0,
        }))
    }
    async fn advance_source_frontier(
        &mut self,
        frontier: SourceFrontier,
        output: &mut dyn FormatEventSink,
    ) -> Result<(), StreamFormatError> {
        self.inner.advance_source_frontier(frontier, output).await
    }
    async fn seal(
        &mut self,
        seal: SourceSeal,
        output: &mut dyn FormatEventSink,
    ) -> Result<FormatSealReceipt, StreamFormatError> {
        self.inner.seal(seal, output).await
    }
}

struct ConversationDecoder {
    inner: Box<dyn StreamingPartitionDecoder>,
    agent_graph: bool,
    ordered_graph: bool,
    next_ordinal: usize,
}

fn ordered_graph_node(node_key: &str) -> SessionMutationV1 {
    SessionMutationV1::GraphNode(GraphNodeFragment {
        node_key: node_key.to_owned(),
        request: serde_json::to_vec(&json!({"role":"user","content":node_key})).unwrap(),
    })
}

fn ordered_graph_mutation(ordinal: usize) -> SessionMutationV1 {
    match ordinal {
        0 => ordered_graph_node("parent-a"),
        1 => ordered_graph_node("parent-b"),
        2 => SessionMutationV1::GraphEdge(GraphEdgeFragment {
            from: "parent-a".to_owned(),
            to: "child".to_owned(),
        }),
        3 => SessionMutationV1::GraphEdge(GraphEdgeFragment {
            from: "parent-b".to_owned(),
            to: "child".to_owned(),
        }),
        4 => ordered_graph_node("child"),
        5 => SessionMutationV1::GraphEdge(GraphEdgeFragment {
            from: "child".to_owned(),
            to: "grandchild".to_owned(),
        }),
        6 => ordered_graph_node("grandchild"),
        _ => panic!("the ordered graph fixture contains exactly seven records"),
    }
}

#[async_trait(?Send)]
impl StreamingPartitionDecoder for ConversationDecoder {
    async fn next_batch(
        &mut self,
        budget: DecodeBatchBudget,
    ) -> Result<DecodeStep, StreamFormatError> {
        let mut step = self.inner.next_batch(budget).await?;
        if let DecodeStep::Batch(batch) = &mut step {
            for fragment in &mut batch.fragments {
                assert!(matches!(
                    fragment.mutation,
                    SessionMutationV1::DeferredRecordedRequest(_)
                ));
                // Only the test format's neutral body projection differs. Keep the
                // actual bounded decoder, lease, identities, event time and frontier.
                fragment.mutation = if self.ordered_graph {
                    let mutation = ordered_graph_mutation(self.next_ordinal);
                    self.next_ordinal += 1;
                    mutation
                } else if self.agent_graph {
                    SessionMutationV1::GraphNode(GraphNodeFragment {
                        node_key: "node".into(),
                        request: br#"{"role":"user","content":"hi"}"#.to_vec(),
                    })
                } else {
                    SessionMutationV1::ConversationTurn(ConversationTurnFragment {
                        role: "user".into(),
                        content: b"hi".to_vec(),
                        turn_ordinal: 0,
                        request_token_limits: None,
                    })
                };
            }
        }
        Ok(step)
    }
    fn resume_state(&self) -> Result<DecoderResumeState, StreamFormatError> {
        self.inner.resume_state()
    }
}

#[derive(Debug)]
struct ObservedConversationFactory(Arc<SourceProbe>);

static SEAL_PROGRAM: LazyLock<
    aiperf_workloads::streaming::session::StreamingSessionProgramDescriptor,
> = LazyLock::new(|| {
    use aiperf_workloads::streaming::session::{
        StreamingSessionProgramFactory, conversation::StreamingConversationProgramFactory,
    };
    aiperf_workloads::streaming::session::StreamingSessionProgramDescriptor {
        id: "inventory_seal_conversation",
        ..StreamingConversationProgramFactory.descriptor().clone()
    }
});

impl aiperf_workloads::streaming::session::StreamingSessionProgramFactory
    for ObservedConversationFactory
{
    fn descriptor(
        &self,
    ) -> &'static aiperf_workloads::streaming::session::StreamingSessionProgramDescriptor {
        &SEAL_PROGRAM
    }

    fn validate(
        &self,
        authored: &RawValue,
        format: &StreamingFormatDescriptor,
        workload: &aiperf_core::model::exchange::catalog::WorkloadDescriptor,
    ) -> Result<
        Box<dyn aiperf_workloads::streaming::session::ValidatedStreamingSessionProgramConfig>,
        aiperf_workloads::streaming::session::SessionCoordinatorError,
    > {
        aiperf_workloads::streaming::session::conversation::StreamingConversationProgramFactory
            .validate(authored, format, workload)
    }

    fn prepare(
        &self,
        config: Box<
            dyn aiperf_workloads::streaming::session::ValidatedStreamingSessionProgramConfig,
        >,
        context: &aiperf_workloads::streaming::session::StreamingSessionPrepareContext,
    ) -> Result<
        Box<dyn aiperf_workloads::streaming::session::StreamingSessionCoordinator>,
        aiperf_workloads::streaming::session::SessionCoordinatorError,
    > {
        self.0
            .budgets
            .lock()
            .unwrap()
            .insert("sessions", context.session_state_budget.clone());
        Ok(Box::new(ObservedConversation {
            inner: aiperf_workloads::streaming::session::conversation::StreamingConversationProgramFactory
                .prepare(config, context)?,
            probe: self.0.clone(),
        }))
    }
}

#[derive(Debug)]
struct ObservedGraphFactory(Arc<SourceProbe>);

static ORDERED_GRAPH_PROGRAM: LazyLock<
    aiperf_workloads::streaming::session::StreamingSessionProgramDescriptor,
> = LazyLock::new(|| {
    use aiperf_workloads::streaming::session::{
        StreamingSessionProgramFactory, agent_graph::StreamingAgentGraphProgramFactory,
    };
    aiperf_workloads::streaming::session::StreamingSessionProgramDescriptor {
        id: "inventory_agent_graph_successors",
        ..StreamingAgentGraphProgramFactory.descriptor().clone()
    }
});

impl aiperf_workloads::streaming::session::StreamingSessionProgramFactory for ObservedGraphFactory {
    fn descriptor(
        &self,
    ) -> &'static aiperf_workloads::streaming::session::StreamingSessionProgramDescriptor {
        &ORDERED_GRAPH_PROGRAM
    }

    fn validate(
        &self,
        authored: &RawValue,
        format: &StreamingFormatDescriptor,
        workload: &aiperf_core::model::exchange::catalog::WorkloadDescriptor,
    ) -> Result<
        Box<dyn aiperf_workloads::streaming::session::ValidatedStreamingSessionProgramConfig>,
        aiperf_workloads::streaming::session::SessionCoordinatorError,
    > {
        aiperf_workloads::streaming::session::agent_graph::StreamingAgentGraphProgramFactory
            .validate(authored, format, workload)
    }

    fn prepare(
        &self,
        config: Box<
            dyn aiperf_workloads::streaming::session::ValidatedStreamingSessionProgramConfig,
        >,
        context: &aiperf_workloads::streaming::session::StreamingSessionPrepareContext,
    ) -> Result<
        Box<dyn aiperf_workloads::streaming::session::StreamingSessionCoordinator>,
        aiperf_workloads::streaming::session::SessionCoordinatorError,
    > {
        Ok(Box::new(ObservedGraph {
            inner:
                aiperf_workloads::streaming::session::agent_graph::StreamingAgentGraphProgramFactory
                    .prepare(config, context)?,
            probe: self.0.clone(),
        }))
    }
}

// Preserve the production coordinator and sink while recording the actual
// action-emission/terminal-feedback order at their boundary.
struct ObservedGraph {
    inner: Box<dyn StreamingSessionCoordinator>,
    probe: Arc<SourceProbe>,
}

#[async_trait(?Send)]
impl StreamingSessionCoordinator for ObservedGraph {
    fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        self.inner.record_memory(tracker);
    }

    fn retained_program_frontier(
        &mut self,
        arena: &aiperf_core::segment_store::program::ProgramArena,
    ) -> Result<Option<u32>, aiperf_workloads::streaming::eviction::RetainedFrontierError> {
        self.inner.retained_program_frontier(arena)
    }

    fn has_pending_retirement(&self) -> bool {
        self.inner.has_pending_retirement()
    }

    async fn ingest(
        &mut self,
        fragment: StreamingSessionFragment,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        let declares_child = matches!(
            &fragment.mutation,
            SessionMutationV1::GraphNode(node) if node.node_key == "child"
        );
        let result = self
            .inner
            .ingest(
                fragment,
                &mut ObservedActionSink {
                    inner: output,
                    probe: &self.probe,
                },
            )
            .await;
        if declares_child && result.is_ok() {
            self.probe.graph_child_declaration.send(()).unwrap();
        }
        result
    }

    async fn advance_watermark(
        &mut self,
        watermark: aiperf_workloads::streaming::format::SessionWatermark,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.inner
            .advance_watermark(
                watermark,
                &mut ObservedActionSink {
                    inner: output,
                    probe: &self.probe,
                },
            )
            .await
    }

    async fn observe_execution(
        &mut self,
        event: ActionExecutionEvent,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        if let ActionExecutionEvent::Terminal(receipt) = &event {
            let mut order = self.probe.graph_order.lock().unwrap();
            let action_id = receipt.event.action_id;
            if order.contains(&GraphOrderEvent::Emitted(action_id)) {
                order.push(GraphOrderEvent::Terminal(action_id));
            }
        }
        self.inner
            .observe_execution(
                event,
                &mut ObservedActionSink {
                    inner: output,
                    probe: &self.probe,
                },
            )
            .await
    }

    async fn seal(
        &mut self,
        seal: SourceSeal,
        output: &mut dyn DatasetActionSink,
    ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
        self.inner
            .seal(
                seal,
                &mut ObservedActionSink {
                    inner: output,
                    probe: &self.probe,
                },
            )
            .await
    }
}

// Observe the actual coordinator boundary without changing its policy, payloads,
// leases, receipt ordering, or the production pipeline's sink capacity.
struct ObservedConversation {
    inner: Box<dyn StreamingSessionCoordinator>,
    probe: Arc<SourceProbe>,
}

struct ObservedActionSink<'a> {
    inner: &'a mut dyn DatasetActionSink,
    probe: &'a SourceProbe,
}

#[async_trait(?Send)]
impl DatasetActionSink for ObservedActionSink<'_> {
    fn remaining_action_capacity(&self) -> Option<usize> {
        self.inner.remaining_action_capacity()
    }

    async fn send_action(
        &mut self,
        action: ExecutableDatasetAction,
    ) -> Result<(), SessionCoordinatorError> {
        let terminal = if let DatasetActionV1::SessionTerminal(terminal) = action.payload() {
            assert_eq!(terminal.reason, "verified_finite_seal");
            Some(action.action_id())
        } else {
            None
        };
        let graph_action =
            matches!(action.payload(), DatasetActionV1::GraphNode(_)).then(|| action.action_id());
        self.inner.send_action(action).await?;
        if let Some(id) = terminal {
            self.probe.retirement.lock().unwrap().emitted.push(id);
        }
        if let Some(id) = graph_action {
            self.probe
                .graph_order
                .lock()
                .unwrap()
                .push(GraphOrderEvent::Emitted(id));
        }
        Ok(())
    }

    async fn advance_causal_frontier(
        &mut self,
        frontier: SessionCausalFrontier,
    ) -> Result<(), SessionCoordinatorError> {
        self.inner.advance_causal_frontier(frontier).await
    }
}

#[async_trait(?Send)]
impl StreamingSessionCoordinator for ObservedConversation {
    fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        self.inner.record_memory(tracker);
    }

    fn retained_program_frontier(
        &mut self,
        arena: &aiperf_core::segment_store::program::ProgramArena,
    ) -> Result<Option<u32>, aiperf_workloads::streaming::eviction::RetainedFrontierError> {
        self.inner.retained_program_frontier(arena)
    }

    fn has_pending_retirement(&self) -> bool {
        self.inner.has_pending_retirement()
    }

    async fn ingest(
        &mut self,
        fragment: StreamingSessionFragment,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.inner
            .ingest(
                fragment,
                &mut ObservedActionSink {
                    inner: output,
                    probe: &self.probe,
                },
            )
            .await
    }

    async fn advance_watermark(
        &mut self,
        watermark: aiperf_workloads::streaming::format::SessionWatermark,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.inner
            .advance_watermark(
                watermark,
                &mut ObservedActionSink {
                    inner: output,
                    probe: &self.probe,
                },
            )
            .await
    }

    async fn observe_execution(
        &mut self,
        event: ActionExecutionEvent,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        if let ActionExecutionEvent::Terminal(receipt) = &event {
            let mut retirement = self.probe.retirement.lock().unwrap();
            if retirement.emitted.contains(&receipt.event.action_id) {
                assert_eq!(receipt.disposition, ActionTerminalDisposition::Completed);
                retirement.completed.push(receipt.event.action_id);
            }
        }
        self.inner
            .observe_execution(
                event,
                &mut ObservedActionSink {
                    inner: output,
                    probe: &self.probe,
                },
            )
            .await
    }

    async fn seal(
        &mut self,
        seal: SourceSeal,
        output: &mut dyn DatasetActionSink,
    ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
        // Admission is not completion: source seal can run before the last HTTP
        // reply. Assert the pre-seal boundary HERE, not in that reply's handler.
        assert_eq!(
            self.probe.physical_eofs.load(Ordering::SeqCst),
            0,
            "no session closes before finite seal"
        );
        {
            let mut retirement = self.probe.retirement.lock().unwrap();
            assert!(
                retirement.emitted.is_empty(),
                "no logical retirement before finite seal"
            );
            retirement.seal_calls += 1;
        }
        let receipt = self
            .inner
            .seal(
                seal,
                &mut ObservedActionSink {
                    inner: output,
                    probe: &self.probe,
                },
            )
            .await?;
        let mut retirement = self.probe.retirement.lock().unwrap();
        let emitted = retirement.emitted.len();
        retirement.seal_bursts.push(emitted);
        Ok(receipt)
    }
}

pub(super) fn register(registry: &mut AIPerfRegistry, probe: Arc<SourceProbe>) {
    for agent_graph in [false, true] {
        registry
            .register_stream_format(Arc::new(ConversationFormatFactory {
                agent_graph,
                ordered_graph: false,
                stock_probe: None,
            }))
            .unwrap();
    }
    registry
        .register_stream_format(Arc::new(ConversationFormatFactory {
            agent_graph: true,
            ordered_graph: true,
            stock_probe: None,
        }))
        .unwrap();
    registry
        .register_stream_format(Arc::new(ConversationFormatFactory {
            agent_graph: false,
            ordered_graph: false,
            stock_probe: Some(probe.clone()),
        }))
        .unwrap();
    registry
        .register_stream_session_program(Arc::new(ObservedGraphFactory(probe.clone())))
        .unwrap();
    registry
        .register_stream_session_program(Arc::new(ObservedConversationFactory(probe)))
        .unwrap();
}

#[test]
fn production_request_only_conversation_and_explicit_terminal_close_each_session_once() {
    production_conversation(None, false, false);
    production_conversation(None, true, false);
}

#[test]
fn production_conversation_request_limit_counts_http_not_midstream_retirements() {
    production_conversation(Some(3), false, false);
}

#[test]
fn production_agent_graph_defaults_the_declared_terminal_binding() {
    production_conversation(None, false, true);
}

#[test]
fn production_agent_graph_delays_dependent_successors_until_predecessors_terminate() {
    use std::io::{BufReader, Read as _, Write as _};

    let (fixture, source_dropped) = Fixture::new(false);
    let mut records = String::new();
    for ordinal in 0..7 {
        let record = json!({
            "schema":"dynamo.request.trace.v1", "event_type":"request_end",
            "event_time_unix_ms":1000 + ordinal,
            "agent_context":{"session_id":"ordered-graph-session"},
            "request":{"request_id":format!("ordered-{ordinal}"), "model":"mock",
                "input_tokens":32, "output_tokens":1, "total_time_ms":0.0, "ttft_ms":0.0,
                "replay":{"trace_block_size":16,"input_length":32,
                    "input_sequence_hashes":[111222333444555_i64,666777888999000_i64]}}
        });
        records.push_str(&format!("{record}\n"));
    }
    std::fs::write(fixture.scratch.path().join("source/000.jsonl"), records).unwrap();

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let closed = fixture.probe.physical_eofs.clone();
    let observed = closed.clone();
    let arrivals = Arc::new(AtomicUsize::new(0));
    let requests = arrivals.clone();
    let child_declared = fixture
        .probe
        .graph_child_declared
        .lock()
        .unwrap()
        .take()
        .expect("ordered graph declaration receiver");
    let (done, receiver) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        accept_bounded(&listener, 1, &receiver, DEADLINE, |socket| {
            socket.set_read_timeout(Some(DEADLINE)).unwrap();
            socket.set_write_timeout(Some(DEADLINE)).unwrap();
            let mut writer = socket.try_clone().unwrap();
            let mut reader = BufReader::new(socket);
            for expected in ["parent-a", "parent-b", "child", "grandchild"] {
                let mut bytes = Vec::new();
                let mut byte = [0u8; 1];
                while !bytes.ends_with(b"\r\n\r\n") {
                    reader.read_exact(&mut byte).unwrap();
                    bytes.push(byte[0]);
                }
                let headers = String::from_utf8(bytes).unwrap();
                let length: usize = headers
                    .lines()
                    .find_map(|line| {
                        let (key, value) = line.split_once(':')?;
                        key.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse().unwrap())
                    })
                    .unwrap();
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let request: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(request["messages"][0]["content"], expected);
                requests.fetch_add(1, Ordering::SeqCst);
                if expected == "parent-a" {
                    // Keep both parents nonterminal until the target declaration.
                    // Otherwise an early HTTP reply could make incorrect behavior
                    // look correct by resolving a parent before the child arrives.
                    child_declared
                        .recv_timeout(DEADLINE)
                        .expect("child declaration precedes every parent terminal");
                }
                let body = concat!(
                    "data: {\"id\":\"test\",\"object\":\"chat.completion.chunk\",\"model\":\"mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
                    "data: {\"id\":\"test\",\"object\":\"chat.completion.chunk\",\"model\":\"mock\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                );
                write!(writer,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}", body.len()).unwrap();
                writer.flush().unwrap();
            }
            let mut byte = [0u8; 1];
            assert_eq!(reader.read(&mut byte).unwrap(), 0);
            observed.fetch_add(1, Ordering::SeqCst);
        })
        .expect("one sticky HTTP connection carries all four graph actions")
    });
    let server = ServerJoin {
        done: Some(done),
        thread: Some(thread),
    };

    fixture.execute_ordered_agent_graph(&format!("http://{address}/v1"));
    assert_eq!(server.finish(), 1);
    assert_eq!(arrivals.load(Ordering::SeqCst), 4);
    assert_eq!(closed.load(Ordering::SeqCst), 1);
    source_dropped.recv_timeout(DEADLINE).unwrap();

    let order = fixture.probe.graph_order.lock().unwrap();
    let emitted: Vec<_> = order
        .iter()
        .filter_map(|event| match event {
            GraphOrderEvent::Emitted(action_id) => Some(*action_id),
            GraphOrderEvent::Terminal(_) => None,
        })
        .collect();
    let terminals: Vec<_> = order
        .iter()
        .filter_map(|event| match event {
            GraphOrderEvent::Terminal(action_id) => Some(*action_id),
            GraphOrderEvent::Emitted(_) => None,
        })
        .collect();
    assert_eq!(emitted.len(), 4, "one action per graph node: {order:?}");
    assert_eq!(terminals.len(), 4, "one terminal per action: {order:?}");
    assert_eq!(
        emitted
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        4,
        "no graph action is emitted twice: {order:?}"
    );
    assert_eq!(
        terminals
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        4,
        "no action terminates twice: {order:?}"
    );
    let position = |expected| {
        order
            .iter()
            .position(|event| *event == expected)
            .expect("recorded graph event")
    };
    let child_emission = position(GraphOrderEvent::Emitted(emitted[2]));
    for parent in emitted.iter().take(2) {
        assert!(
            position(GraphOrderEvent::Terminal(*parent)) < child_emission,
            "both parent terminals precede the child action: {order:?}"
        );
    }
    assert!(
        position(GraphOrderEvent::Terminal(emitted[2]))
            < position(GraphOrderEvent::Emitted(emitted[3])),
        "the child terminal precedes the grandchild action: {order:?}"
    );
    drop(order);

    let report: Value = serde_json::from_slice(
        &std::fs::read(fixture.probe.artifacts.join("aiperf-v2.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        report["metrics"]["input_sequence_length"]["series"][0]["stats"]["count"],
        4
    );
    assert_eq!(
        report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"],
        0.0
    );
}

struct ServerJoin {
    done: Option<mpsc::Sender<()>>,
    thread: Option<std::thread::JoinHandle<usize>>,
}

impl ServerJoin {
    fn stop(&mut self) {
        if let Some(done) = self.done.take() {
            let _ = done.send(());
        }
    }

    fn finish(mut self) -> usize {
        self.stop();
        self.thread
            .take()
            .unwrap()
            .join()
            .expect("bounded HTTP server")
    }
}

impl Drop for ServerJoin {
    fn drop(&mut self) {
        self.stop();
        if let Some(thread) = self.thread.take() {
            // Also join on a producer assertion failure; do not leave detached
            // accept or socket threads behind while another test starts.
            let _ = thread.join();
        }
    }
}

fn accept_bounded(
    listener: &std::net::TcpListener,
    expected: usize,
    done: &mpsc::Receiver<()>,
    timeout: Duration,
    mut accepted: impl FnMut(std::net::TcpStream),
) -> std::io::Result<usize> {
    listener.set_nonblocking(true)?;
    let deadline = std::time::Instant::now() + timeout;
    let mut count = 0;
    while count < expected && std::time::Instant::now() < deadline {
        match listener.accept() {
            Ok((socket, _)) => {
                accepted(socket);
                count += 1;
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                match done.try_recv() {
                    Ok(()) | Err(mpsc::TryRecvError::Disconnected) => break,
                    Err(mpsc::TryRecvError::Empty) => {}
                }
                std::thread::sleep(
                    Duration::from_millis(1)
                        .min(deadline.saturating_duration_since(std::time::Instant::now())),
                );
            }
            Err(error) => return Err(error),
        }
    }
    Ok(count)
}

#[test]
fn missing_http_requests_end_at_the_accept_deadline_or_producer_completion() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let (done, receiver) = mpsc::channel();
    assert_eq!(
        accept_bounded(&listener, 1, &receiver, Duration::from_millis(5), |_| {
            panic!("no request was sent")
        })
        .unwrap(),
        0
    );
    let socket = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    done.send(()).unwrap();
    let mut sockets = Vec::new();
    assert_eq!(
        accept_bounded(&listener, 2, &receiver, DEADLINE, |socket| {
            sockets.push(socket);
        })
        .unwrap(),
        1,
        "a producer that returned after one request cannot leave accept waiting for two"
    );
    drop(sockets);
    drop(socket);
}

#[test]
fn production_stock_local_conversation_seal_burst_outgrows_decode_capacity() {
    production_conversation_with_source(None, false, false, true);
}

fn production_conversation(limit: Option<u64>, explicit_terminal: bool, agent_graph: bool) {
    production_conversation_with_source(limit, explicit_terminal, agent_graph, false);
}

fn production_conversation_with_source(
    limit: Option<u64>,
    explicit_terminal: bool,
    agent_graph: bool,
    stock_source: bool,
) {
    use std::io::{Read as _, Write as _};
    let (fixture, source_dropped) = Fixture::new(false);
    let source = fixture.scratch.path().join("source");
    // Existing cases retain their checked per-partition fixture frontiers.
    // The stock case uses the real LocalSource, no injected frontier, no action
    // limit, and disables hard-watermark retirement: all sessions close at seal.
    // With one active HTTP action, at least seven of eight sessions are already
    // idle at seal, exceeding the six-action decode capacity in a single call.
    let sessions = if stock_source { 8 } else { 5 };
    for ordinal in 0..sessions {
        let record = json!({
            "schema":"dynamo.request.trace.v1", "event_type":"request_end",
            "event_time_unix_ms":1000 + ordinal,
            "agent_context":{"session_id":format!("session-{ordinal}")},
            "request":{"request_id":format!("request-{ordinal}"), "model":"mock",
                "input_tokens":32, "output_tokens":1, "total_time_ms":0.0, "ttft_ms":0.0,
                "replay":{"trace_block_size":16,"input_length":32,
                    "input_sequence_hashes":[111222333444555_i64,666777888999000_i64]}}
        });
        std::fs::write(
            source.join(format!("{ordinal:03}.jsonl")),
            format!("{record}\n"),
        )
        .unwrap();
    }
    let expected = limit.map_or(sessions, |limit| limit as usize);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let closed = fixture.probe.physical_eofs.clone();
    let observed = closed.clone();
    let arrivals = Arc::new(AtomicUsize::new(0));
    let requests = arrivals.clone();
    let (close_tx, close_rx) = mpsc::channel();
    let close_rx = Arc::new(Mutex::new(close_rx));
    let (done, receiver) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        let mut handlers = Vec::new();
        let accepted = accept_bounded(&listener, expected, &receiver, DEADLINE, |mut socket| {
            let observed = observed.clone();
            let requests = requests.clone();
            let close_tx = close_tx.clone();
            let close_rx = close_rx.clone();
            handlers.push(std::thread::spawn(move || {
            socket.set_read_timeout(Some(DEADLINE)).unwrap();
            socket.set_write_timeout(Some(DEADLINE)).unwrap();
            let mut bytes = Vec::new();
            let mut byte = [0u8; 1];
            while !bytes.ends_with(b"\r\n\r\n") {
                socket.read_exact(&mut byte).unwrap();
                bytes.push(byte[0]);
            }
            let headers = String::from_utf8(bytes).unwrap();
            let length: usize = headers
                .lines()
                .find_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    key.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse().unwrap())
                })
                .unwrap();
            let mut body = vec![0; length];
            socket.read_exact(&mut body).unwrap();
            let request: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(request["messages"][0]["content"], "hi");
            if requests.fetch_add(1, Ordering::SeqCst) + 1 == expected && !agent_graph && !stock_source {
                close_rx.lock().unwrap().recv_timeout(DEADLINE)
                    .expect("checked retirement must close an earlier session before the last HTTP reply");
                assert!(observed.load(Ordering::SeqCst) > 0);
            }
            let body = concat!(
                "data: {\"id\":\"test\",\"object\":\"chat.completion.chunk\",\"model\":\"mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
                "data: {\"id\":\"test\",\"object\":\"chat.completion.chunk\",\"model\":\"mock\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n"
            );
            write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}", body.len()).unwrap();
            socket.flush().unwrap();
            // Never close from the server side: observe one physical EOF per
            // session, including inferred retirement and the final run drain.
            assert_eq!(socket.read(&mut byte).unwrap(), 0);
            observed.fetch_add(1, Ordering::SeqCst);
            close_tx.send(()).unwrap();
            }));
        });
        // Reap every accepted handler even if accept or another handler failed.
        let mut failed = false;
        for handler in handlers {
            failed |= handler.join().is_err();
        }
        assert!(!failed, "HTTP request/EOF handler failed");
        accepted.expect("bounded HTTP accept")
    });
    let server = ServerJoin {
        done: Some(done),
        thread: Some(thread),
    };
    if stock_source {
        fixture.execute_stock_conversation(&format!("http://{address}/v1"));
    } else {
        fixture.execute_with(
            &format!("http://{address}/v1"),
            false,
            json!({"type":"http"}),
            Some((limit, sessions, explicit_terminal, agent_graph)),
        );
    }
    assert_eq!(server.finish(), expected, "accepted HTTP request count");
    assert_eq!(
        fixture
            .probe
            .published_partition_frontiers
            .load(Ordering::SeqCst),
        if stock_source {
            0
        } else if limit.is_some() {
            expected - 1
        } else {
            expected
        },
        "checked boundaries must precede the limit; the final boundary stays unpulled"
    );
    assert_eq!(closed.load(Ordering::SeqCst), expected);
    if stock_source {
        let retirement = fixture.probe.retirement.lock().unwrap();
        assert_eq!(retirement.seal_calls, 1);
        assert_eq!(retirement.seal_bursts.len(), 1);
        assert!(
            retirement.seal_bursts[0] > 6,
            "one actual seal call must emit more terminals than decoded capacity"
        );
        assert_eq!(retirement.emitted.len(), sessions);
        assert_eq!(retirement.completed.len(), sessions);
        let emitted: std::collections::BTreeSet<_> = retirement.emitted.iter().copied().collect();
        let completed: std::collections::BTreeSet<_> =
            retirement.completed.iter().copied().collect();
        assert_eq!(emitted.len(), sessions, "one terminal per session");
        assert_eq!(
            completed, emitted,
            "all terminal acknowledgements follow production session close"
        );
        let budgets = fixture.probe.budgets.lock().unwrap();
        assert_eq!(
            budgets.len(),
            4,
            "actual production budget handles were captured"
        );
        for (name, budget) in budgets.iter() {
            let snapshot = budget.snapshot();
            assert_eq!((snapshot.used_items, snapshot.used_bytes), (0, 0), "{name}");
            assert!(
                snapshot.high_water_items <= budget.limits().max_items,
                "{name}"
            );
            assert!(
                snapshot.high_water_bytes <= budget.limits().max_bytes,
                "{name}"
            );
        }
        let state = &budgets["sessions"];
        assert_eq!(state.limits().max_items, 18);
        assert!(state.snapshot().high_water_items >= sessions);
    } else {
        source_dropped.recv_timeout(DEADLINE).unwrap();
    }
    let report: Value = serde_json::from_slice(
        &std::fs::read(fixture.probe.artifacts.join("aiperf-v2.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        report["metrics"]["input_sequence_length"]["series"][0]["stats"]["count"],
        expected
    );
    assert_eq!(
        report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"],
        0.0
    );
}
