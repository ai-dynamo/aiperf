// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared real production streaming assembly fixture.
#![cfg(feature = "streaming")]

use std::{
    io::Write,
    path::PathBuf,
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

use aiperf_core::clock::SimClock;
use aiperf_engine::kernel::{
    control_reader::LiveGpuTelemetry,
    event_writer,
    event_writer::{Sequencer, WriterOutcome},
};
use aiperf_workloads::streaming::source::{
    OpenedStreamingDatasetSource, PreparedStreamingDatasetSource, SourceEvent, SourceFrontier,
    SourceSnapshotReceipt, StreamSourceError, StreamingDatasetSource,
    StreamingDatasetSourceFactory, StreamingSourceDescriptor, StreamingSourcePrepareContext,
    StreamingStopReceiver, ValidatedStreamingSourceConfig,
};
use aiperf_workloads::streaming::sources::local::LocalSourceFactory;
use async_trait::async_trait;
use serde_json::{Value, json, value::RawValue};
use {
    aiperf_engine::capture::execute::live_publisher::LivePublisherInputs,
    aiperf_engine::runtime::application::Application,
    aiperf_engine::runtime::application::EnvelopeV2,
    aiperf_engine::runtime::application::OperationV2,
    aiperf_engine::runtime::coordinator::ResponseV2,
    aiperf_engine::runtime::execution_factories::native_execution_factories,
    aiperf_engine::runtime::extensions::AIPerfRegistry,
    aiperf_engine::runtime::extensions::AIPerfRegistryFactory,
    aiperf_engine::runtime::extensions::BuiltinAIPerfRegistryFactory,
    aiperf_engine::runtime::extensions::ExtensionError,
    aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver,
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
};

pub(super) const DEADLINE: Duration = Duration::from_secs(30);

static SOURCE_DESCRIPTOR: LazyLock<StreamingSourceDescriptor> =
    LazyLock::new(|| StreamingSourceDescriptor {
        id: "inventory_local",
        // These fixture records guarantee stable producer identities and event
        // timestamps; unlike arbitrary local input they can prove both axes.
        has_event_time: true,
        has_stable_record_ids: true,
        ..LocalSourceFactory.descriptor().clone()
    });

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum GraphOrderEvent {
    Emitted(aiperf_workloads::streaming::identity::StableActionId),
    Terminal(aiperf_workloads::streaming::identity::StableActionId),
}

#[derive(Debug, Default)]
pub(super) struct RetirementProbe {
    pub(super) seal_calls: usize,
    pub(super) seal_bursts: Vec<usize>,
    pub(super) emitted: Vec<aiperf_workloads::streaming::identity::StableActionId>,
    pub(super) completed: Vec<aiperf_workloads::streaming::identity::StableActionId>,
}

#[derive(Debug)]
pub(super) struct SourceProbe {
    pub(super) artifacts: PathBuf,
    expects_inventory: bool,
    pulls: AtomicUsize,
    prepares: AtomicUsize,
    opens: AtomicUsize,
    frontier_after_partition: AtomicBool,
    pub(super) published_partition_frontiers: AtomicUsize,
    pub(super) budgets: Mutex<
        std::collections::BTreeMap<
            &'static str,
            aiperf_workloads::streaming::budget::StreamingResourceBudget,
        >,
    >,
    pub(super) retirement: Mutex<RetirementProbe>,
    pub(super) graph_order: Mutex<Vec<GraphOrderEvent>>,
    pub(super) graph_child_declaration: mpsc::Sender<()>,
    pub(super) graph_child_declared: Mutex<Option<mpsc::Receiver<()>>>,
    pub(super) physical_eofs: Arc<AtomicUsize>,
    dropped: Mutex<Option<mpsc::Sender<()>>>,
}

#[derive(Debug)]
struct ObservedLocalFactory(Arc<SourceProbe>);

impl StreamingDatasetSourceFactory for ObservedLocalFactory {
    fn descriptor(&self) -> &'static StreamingSourceDescriptor {
        &SOURCE_DESCRIPTOR
    }

    fn validate(
        &self,
        authored: &RawValue,
    ) -> Result<Box<dyn ValidatedStreamingSourceConfig>, StreamSourceError> {
        LocalSourceFactory.validate(authored)
    }

    fn prepare(
        &self,
        config: Box<dyn ValidatedStreamingSourceConfig>,
        context: &StreamingSourcePrepareContext,
    ) -> Result<Box<dyn PreparedStreamingDatasetSource>, StreamSourceError> {
        self.0.prepares.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(ObservedPreparedSource {
            inner: LocalSourceFactory.prepare(config, context)?,
            probe: self.0.clone(),
        }))
    }
}

struct ObservedPreparedSource {
    inner: Box<dyn PreparedStreamingDatasetSource>,
    probe: Arc<SourceProbe>,
}

#[async_trait(?Send)]
impl PreparedStreamingDatasetSource for ObservedPreparedSource {
    async fn open(
        self: Box<Self>,
        stop: StreamingStopReceiver,
    ) -> Result<OpenedStreamingDatasetSource, StreamSourceError> {
        self.probe.opens.fetch_add(1, Ordering::SeqCst);
        let opened = self.inner.open(stop).await?;
        Ok(OpenedStreamingDatasetSource {
            source: Box::new(ObservedSource {
                inner: opened.source,
                probe: self.probe,
                pending_frontier: None,
            }),
            control: opened.control,
        })
    }
}

struct ObservedSource {
    inner: Box<dyn StreamingDatasetSource>,
    probe: Arc<SourceProbe>,
    pending_frontier: Option<SourceFrontier>,
}

#[async_trait(?Send)]
impl StreamingDatasetSource for ObservedSource {
    fn snapshot(&self) -> &SourceSnapshotReceipt {
        self.inner.snapshot()
    }

    async fn next_event(&mut self) -> Result<SourceEvent, StreamSourceError> {
        if self.probe.pulls.fetch_add(1, Ordering::SeqCst) == 0 {
            assert_eq!(
                self.probe
                    .artifacts
                    .join("memory_inventory_admission.json")
                    .exists(),
                self.probe.expects_inventory,
                "the production admission artifact precedes the first source pull"
            );
            assert!(
                !self
                    .probe
                    .artifacts
                    .join("memory_inventory_final.json")
                    .exists()
            );
        }
        if let Some(frontier) = self.pending_frontier.take() {
            self.probe
                .published_partition_frontiers
                .fetch_add(1, Ordering::SeqCst);
            return Ok(SourceEvent::Frontier(frontier));
        }
        let event = self.inner.next_event().await?;
        if self.probe.frontier_after_partition.load(Ordering::SeqCst)
            && let SourceEvent::Partition(partition) = &event
        {
            // Local finite inventory batches its own frontier after all ready
            // partitions. This fixture explicitly publishes each discovered
            // position first, so retirement precedes the endpoint-action limit.
            // Later partitions have strictly greater assigned positions; the
            // real format projects only event times it has actually decoded.
            self.pending_frontier = Some(SourceFrontier {
                through: partition.position(),
            });
        }
        Ok(event)
    }
}

impl Drop for ObservedSource {
    fn drop(&mut self) {
        if let Some(sender) = self.probe.dropped.lock().unwrap().take() {
            let _ = sender.send(());
        }
    }
}

struct ObservedRegistry(Arc<SourceProbe>);

impl AIPerfRegistryFactory for ObservedRegistry {
    fn build(&self) -> Result<AIPerfRegistry, ExtensionError> {
        let mut registry = BuiltinAIPerfRegistryFactory.build()?;
        registry
            .register_stream_source(Arc::new(ObservedLocalFactory(self.0.clone())))
            .map_err(|error| ExtensionError::rejected(error.to_string()))?;
        super::streaming_production_conversation::register(&mut registry, self.0.clone());
        Ok(registry)
    }
}

#[derive(Clone, Default)]
struct CapturedEvents(Arc<Mutex<Vec<u8>>>);

impl Write for CapturedEvents {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct ConversationOptions {
    requests: Option<u64>,
    sessions: Option<usize>,
    explicit_terminal: bool,
    agent_graph: bool,
    ordered_graph: bool,
}

pub(super) struct Fixture {
    pub(super) scratch: tempfile::TempDir,
    pub(super) probe: Arc<SourceProbe>,
}

impl Fixture {
    pub(super) fn new(expects_inventory: bool) -> (Self, mpsc::Receiver<()>) {
        let scratch = tempfile::tempdir().unwrap();
        let source = scratch.path().join("source");
        let artifacts = scratch.path().join("artifacts");
        std::fs::create_dir(&source).unwrap();
        std::fs::create_dir(&artifacts).unwrap();
        let record = json!({
            "schema": "dynamo.request.trace.v1", "event_type": "request_end",
            "event_time_unix_ms": 1000, "agent_context": {"session_id": "inventory-session"},
            "request": {
                "request_id": "inventory-request", "model": "mock", "input_tokens": 32,
                "output_tokens": 1, "total_time_ms": 10.0, "ttft_ms": 10.0,
                "replay": {"trace_block_size": 16, "input_length": 32,
                           "input_sequence_hashes": [111222333444555_i64, 666777888999000_i64]}
            }
        });
        std::fs::write(source.join("000.jsonl"), format!("{record}\n")).unwrap();
        let (dropped, receiver) = mpsc::channel();
        let (graph_child_declaration, graph_child_declared) = mpsc::channel();
        let probe = Arc::new(SourceProbe {
            artifacts,
            expects_inventory,
            pulls: AtomicUsize::new(0),
            prepares: AtomicUsize::new(0),
            opens: AtomicUsize::new(0),
            frontier_after_partition: AtomicBool::new(false),
            published_partition_frontiers: AtomicUsize::new(0),
            budgets: Mutex::new(Default::default()),
            retirement: Mutex::new(Default::default()),
            graph_order: Mutex::new(Default::default()),
            graph_child_declaration,
            graph_child_declared: Mutex::new(Some(graph_child_declared)),
            physical_eofs: Arc::new(AtomicUsize::new(0)),
            dropped: Mutex::new(Some(dropped)),
        });
        (Self { scratch, probe }, receiver)
    }

    pub(super) fn execute(&self, url: &str, graph_dispatch: bool, transport: Value) -> Vec<Value> {
        self.execute_with(url, graph_dispatch, transport, None)
    }

    pub(super) fn execute_with(
        &self,
        url: &str,
        graph_dispatch: bool,
        transport: Value,
        conversation: Option<(Option<u64>, usize, bool, bool)>,
    ) -> Vec<Value> {
        let conversation =
            conversation.map(|(requests, sessions, explicit_terminal, agent_graph)| {
                ConversationOptions {
                    requests,
                    sessions: Some(sessions),
                    explicit_terminal,
                    agent_graph,
                    ordered_graph: false,
                }
            });
        self.execute_inner(url, graph_dispatch, transport, conversation, false)
    }

    pub(super) fn execute_ordered_agent_graph(&self, url: &str) -> Vec<Value> {
        // Each action is a one-turn issuer session, so four sessions admit all
        // four graph actions without imposing a request pipeline cap.
        self.execute_inner(
            url,
            false,
            json!({"type":"http"}),
            Some(ConversationOptions {
                requests: None,
                sessions: Some(4),
                explicit_terminal: false,
                agent_graph: true,
                ordered_graph: true,
            }),
            false,
        )
    }

    pub(super) fn execute_stock_conversation(&self, url: &str) -> Vec<Value> {
        self.execute_inner(
            url,
            false,
            json!({"type":"http"}),
            Some(ConversationOptions {
                requests: None,
                sessions: Some(8),
                explicit_terminal: false,
                agent_graph: false,
                ordered_graph: false,
            }),
            true,
        )
    }

    /// Exercise public static/execute rejection before the observed production
    /// source is prepared, opened or polled. Native and inactive selection use
    /// static controls, not an unsupported selected shadow producer fallback.
    pub(super) fn assert_selected_shadow_profile_admission(&self) {
        use aiperf_workloads::static_validation::RunRole;

        let application = Application::new(
            format!("blake3:{}", "1".repeat(64)),
            &ObservedRegistry(self.probe.clone()),
            native_execution_factories(),
            Arc::new(BuiltinRunnerGraphInputAdapterResolver::new()),
            Arc::new(BuiltinRunnerDatasetInputAdapterResolver::new()),
            Arc::new(
                aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new(
                ),
            ),
        )
        .unwrap();
        let mut endpoint = aiperf_core::config::model::endpoint::Endpoint::materialized(
            "chat",
            vec!["http://127.0.0.1:1".to_owned()],
        );
        endpoint.streaming = true;
        let transport = json!({"type": "http"});
        let graph_dispatch = false;
        let base = json!({
            "benchmark_id": "streaming-inventory", "artifact_dir": self.probe.artifacts,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "mock"}]},
                "endpoint": serde_json::to_value(&endpoint).unwrap(),
                "transport": transport,
                "dataset_streams": {"reliability": serde_json::to_value(
                    aiperf_core::config::model::dataset_stream::StreamingReliabilityPolicy::default(),
                )
                .unwrap(), "items": [{
                    "id": "replay", "source": {"id": "inventory_local", "config": {
                        "root": self.scratch.path().join("source"), "mode": {"kind": "finite"},
                        "suffix": ".jsonl", "max_partition_bytes": 1048576, "max_scan_entries": 16
                    }},
                    "format": {"id": "streaming_dynamo_trace", "config": {
                        "max_record_bytes": 65536, "max_chunk_bytes": 4096,
                        "max_block_hashes_per_record": 64, "max_block_size": 256,
                        "max_input_length": 1048576
                    }},
                    "session_program": {"id": "streaming_trie", "config": {
                        "window_size": 1, "graph_dispatch": graph_dispatch
                    }},
                    "limits": {"acquired_partitions": 4, "decoded_fragments": 8,
                        "decoded_bytes": 1048576, "state_memory": 4194304, "state_disk": 2097152,
                        "batch_freeze_interval_ms": 2000}
                }]},
                "shadow_replay": {"stream": "replay",
                    "actions": {"request": {"id": "scheduled_request"}},
                    "time": {"mode": "relative"},
                    "ordering": {"watermark": "source_order", "late": "drop"},
                    "overload": {"mode": "backpressure"}
                },
                "phases": [{"name": "profiling", "kind": "profiling", "type": "concurrency",
                            "exclude_from_results": false, "seamless": false,
                            "requests": 1, "concurrency": 1}]
            },
            "cli_command": null, "label": "", "random_seed": 42,
            "planned_replay_traces": [], "sweep_id": null, "trial": 0,
            "variation": null, "variables": {}
        });
        for contract in [None, Some("native"), Some("agentx-1.0.12")] {
            for export in [
                None,
                Some((false, false)),
                Some((false, true)),
                Some((true, false)),
                Some((true, true)),
            ] {
                for outputs in [false, true] {
                    let mut wire = base.clone();
                    wire["cfg"]["artifacts"] = json!({
                        "trace": false, "inputs_path": "inputs.json",
                        "records_path": "records.jsonl", "raw_path": "raw.jsonl"
                    });
                    if let Some(contract) = contract {
                        wire["cfg"]["artifacts"]["profile_contract"] = json!(contract);
                    }
                    if outputs {
                        wire["cfg"]["artifacts"]["outputs_path"] = json!("outputs.json");
                    }
                    if let Some((enabled, json)) = export {
                        wire["cfg"]["export"] = json!({
                            "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
                            "genai_perf": {"enabled": enabled, "json": json, "csv": true},
                            "console_txt": {"enabled": false, "width": 80, "title": "test", "metrics": {},
                                "model_names": [], "usage_diff_threshold_pct": 1.0,
                                "osl_mismatch_threshold_pct": 1.0, "osl_mismatch_max_tokens": 1.0}
                        });
                    }
                    let run = serde_json::from_value(wire).unwrap();
                    let refused = contract == Some("agentx-1.0.12")
                        && (outputs || export.is_some_and(|(enabled, json)| enabled && json));
                    let result = application.validate_run_static(&run, RunRole::InitialPython);
                    if refused {
                        let error = result.unwrap_err().to_string();
                        assert!(
                            error.contains("selected summary JSON and outputs"),
                            "{error}"
                        );
                        assert!(error.contains("shadow_replay"), "{error}");
                        let result = application.handle_v2(
                            EnvelopeV2 {
                                protocol_version: 2,
                                operation: OperationV2::Execute,
                                run,
                            },
                            &Sequencer::new(),
                            None,
                        );
                        assert_ne!(result.exit_code, 0);
                        let ResponseV2::Terminal(terminal) = result.response else {
                            panic!("selected shadow rejection must return a terminal");
                        };
                        let terminal = serde_json::to_string(&terminal).unwrap();
                        assert!(
                            terminal.contains("selected summary JSON and outputs"),
                            "{terminal}"
                        );
                        assert!(terminal.contains("shadow_replay"), "{terminal}");
                    } else {
                        result.unwrap_or_else(|error| {
                            panic!("unchanged shadow policy refused: {error:#}")
                        });
                    }
                    assert_eq!(self.probe.prepares.load(Ordering::SeqCst), 0);
                    assert_eq!(self.probe.opens.load(Ordering::SeqCst), 0);
                    assert_eq!(self.probe.pulls.load(Ordering::SeqCst), 0);
                    assert_eq!(std::fs::read_dir(&self.probe.artifacts).unwrap().count(), 0);
                }
            }
        }
    }

    fn execute_inner(
        &self,
        url: &str,
        graph_dispatch: bool,
        transport: Value,
        conversation: Option<ConversationOptions>,
        stock_source: bool,
    ) -> Vec<Value> {
        self.probe
            .frontier_after_partition
            .store(conversation.is_some() && !stock_source, Ordering::SeqCst);
        let application = Application::new(
            format!("blake3:{}", "1".repeat(64)),
            &ObservedRegistry(self.probe.clone()),
            native_execution_factories(),
            Arc::new(BuiltinRunnerGraphInputAdapterResolver::new()),
            Arc::new(BuiltinRunnerDatasetInputAdapterResolver::new()),
            Arc::new(
                aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new(
                ),
            ),
        )
        .unwrap();
        // The strict endpoint wire requires every materialized member; the
        // fixture builds on the endpoint owner's declared defaults.
        let mut endpoint = aiperf_core::config::model::endpoint::Endpoint::materialized(
            "chat",
            vec![url.to_owned()],
        );
        endpoint.streaming = true;
        if conversation.is_some() {
            endpoint.connection_reuse =
                aiperf_core::model::exchange::measure::ConnectionReuseStrategy::StickyUserSessions;
        }
        let mut authored = json!({
            "benchmark_id": "streaming-inventory", "artifact_dir": self.probe.artifacts,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "mock"}]},
                "endpoint": serde_json::to_value(&endpoint).unwrap(),
                "transport": transport,
                "dataset_streams": {"reliability": serde_json::to_value(
                    aiperf_core::config::model::dataset_stream::StreamingReliabilityPolicy::default(),
                )
                .unwrap(), "items": [{
                    "id": "replay", "source": {"id": "inventory_local", "config": {
                        "root": self.scratch.path().join("source"), "mode": {"kind": "finite"},
                        "suffix": ".jsonl", "max_partition_bytes": 1048576, "max_scan_entries": 16
                    }},
                    "format": {"id": "streaming_dynamo_trace", "config": {
                        "max_record_bytes": 65536, "max_chunk_bytes": 4096,
                        "max_block_hashes_per_record": 64, "max_block_size": 256,
                        "max_input_length": 1048576
                    }},
                    "session_program": {"id": "streaming_trie", "config": {
                        "window_size": 1, "graph_dispatch": graph_dispatch
                    }},
                    "limits": {"acquired_partitions": 4, "decoded_fragments": 8,
                        "decoded_bytes": 1048576, "state_memory": 4194304, "state_disk": 2097152,
                        "batch_freeze_interval_ms": 2000}
                }]},
                "shadow_replay": {"stream": "replay",
                    "actions": {"request": {"id": "scheduled_request"}},
                    "time": {"mode": "relative"},
                    "ordering": {"watermark": "source_order", "late": "drop"},
                    "overload": {"mode": "backpressure"}
                },
                "phases": [{"name": "profiling", "kind": "profiling", "type": "concurrency",
                            "exclude_from_results": false, "seamless": false,
                            "requests": 1, "concurrency": 1}]
            },
            "cli_command": null, "label": "", "random_seed": 42,
            "planned_replay_traces": [], "sweep_id": null, "trial": 0,
            "variation": null, "variables": {}
        });
        if let Some(ConversationOptions {
            requests,
            sessions,
            explicit_terminal,
            agent_graph,
            ordered_graph,
        }) = conversation
        {
            let cfg = &mut authored["cfg"];
            cfg["dataset_streams"]["items"][0]["format"]["id"] = json!("inventory_conversation");
            cfg["dataset_streams"]["items"][0]["session_program"] = json!({"id":"conversation"});
            cfg["phases"][0]["requests"] = json!(requests);
            cfg["phases"][0]["sessions"] = json!(sessions);
            if agent_graph {
                cfg["dataset_streams"]["items"][0]["format"]["id"] = json!(if ordered_graph {
                    "inventory_agent_graph_successors"
                } else {
                    "inventory_agent_graph"
                });
                cfg["dataset_streams"]["items"][0]["session_program"] = json!({"id": if ordered_graph {
                    "inventory_agent_graph_successors"
                } else {
                    "agent_graph"
                }});
                cfg["shadow_replay"]["actions"] = json!({"graph_node":{"id":"scheduled_request"}});
            }
            if explicit_terminal {
                cfg["shadow_replay"]["actions"]["session_terminal"] = json!({"id":"session_state"});
            }
        }
        if stock_source {
            let cfg = &mut authored["cfg"];
            let stream = &mut cfg["dataset_streams"]["items"][0];
            stream["source"]["id"] = json!("local");
            stream["format"]["id"] = json!("inventory_seal_conversation");
            stream["session_program"] = json!({"id":"inventory_seal_conversation", "config": {
                "closure": {"honors_hard_watermark": false}
            }});
            stream["limits"]["decoded_fragments"] = json!(6);
            cfg["shadow_replay"]["actions"]["request"]["config"] = json!({"max_active_actions":1});
        }
        let run = serde_json::from_value(authored).unwrap();
        let output = CapturedEvents::default();
        let (events, writer) = event_writer::spawn(
            output.clone(),
            SimClock::new(),
            event_writer::EVENT_WRITE_DEADLINE,
        );
        let sequencer = Arc::new(Sequencer::new());
        let live = self.probe.expects_inventory.then(|| LivePublisherInputs {
            events: events.clone(),
            sequencer: sequencer.clone(),
            live_gpu_telemetry: LiveGpuTelemetry::unavailable(),
            owned_tree: None,
            memory_census_trigger: None,
            defer_complete_readiness_to_caller: false,
            complete_readiness: Arc::new(std::sync::OnceLock::new()),
        });
        let result = application.handle_v2(
            EnvelopeV2 {
                protocol_version: 2,
                operation: OperationV2::Execute,
                run,
            },
            &sequencer,
            live,
        );
        let ResponseV2::Terminal(terminal) = result.response else {
            panic!("execution must return a terminal");
        };
        let terminal_json = serde_json::to_value(terminal.as_ref()).unwrap();
        assert!(matches!(
            events.finish(&sequencer, *terminal),
            WriterOutcome::Completed
        ));
        assert!(matches!(writer.join().unwrap(), WriterOutcome::Completed));
        let persisted_report = std::fs::read_to_string(self.probe.artifacts.join("aiperf-v2.json"));
        assert_eq!(
            result.exit_code, 0,
            "{terminal_json:#}\npersisted report: {persisted_report:?}"
        );
        if !stock_source {
            assert!(self.probe.pulls.load(Ordering::SeqCst) > 0);
        }
        let bytes = output.0.lock().unwrap();
        String::from_utf8_lossy(&bytes)
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
}
