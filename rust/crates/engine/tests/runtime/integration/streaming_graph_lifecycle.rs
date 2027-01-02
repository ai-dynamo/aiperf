// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production-operation cancellation/error wiring, not a test-local graph drain.
#![cfg(feature = "streaming")]

use std::{
    io::{Read, Write},
    sync::{
        Arc, Condvar, LazyLock, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use aiperf_engine::kernel::event_writer::Sequencer;
use aiperf_workloads::streaming::source::{
    OpenedStreamingDatasetSource, PreparedStreamingDatasetSource, SourceEvent,
    SourceSnapshotReceipt, StreamSourceError, StreamingDatasetSource,
    StreamingDatasetSourceFactory, StreamingSourceDescriptor, StreamingSourcePrepareContext,
    StreamingStopReceiver, ValidatedStreamingSourceConfig,
};
use aiperf_workloads::streaming::sources::local::LocalSourceFactory;
use async_trait::async_trait;
use serde_json::{json, value::RawValue};
use {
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

const DEADLINE: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug)]
enum Exit {
    Seal,
    LiveStop,
    SourceError,
    StopAfterSeal,
}

#[derive(Debug)]
struct Probe {
    admitted: tokio::sync::Notify,
    first_response: tokio::sync::Notify,
    pipeline_retired: (Mutex<bool>, Condvar),
    dropped: AtomicBool,
    exit: Exit,
}

static SOURCE: LazyLock<StreamingSourceDescriptor> = LazyLock::new(|| StreamingSourceDescriptor {
    id: "graph_lifecycle_local",
    has_event_time: true,
    has_stable_record_ids: true,
    ..LocalSourceFactory.descriptor().clone()
});

#[derive(Debug)]
struct SourceFactory(Arc<Probe>);

impl StreamingDatasetSourceFactory for SourceFactory {
    fn descriptor(&self) -> &'static StreamingSourceDescriptor {
        &SOURCE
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
        Ok(Box::new(Prepared {
            inner: LocalSourceFactory.prepare(config, context)?,
            probe: self.0.clone(),
        }))
    }
}

struct Prepared {
    inner: Box<dyn PreparedStreamingDatasetSource>,
    probe: Arc<Probe>,
}

#[async_trait(?Send)]
impl PreparedStreamingDatasetSource for Prepared {
    async fn open(
        self: Box<Self>,
        stop: StreamingStopReceiver,
    ) -> Result<OpenedStreamingDatasetSource, StreamSourceError> {
        let opened = self.inner.open(stop.clone()).await?;
        Ok(OpenedStreamingDatasetSource {
            source: Box::new(Source {
                inner: opened.source,
                probe: self.probe,
                stop,
                partitions: 0,
                has_waited_first: false,
                has_waited: false,
            }),
            control: opened.control,
        })
    }
}

struct Source {
    inner: Box<dyn StreamingDatasetSource>,
    probe: Arc<Probe>,
    stop: StreamingStopReceiver,
    partitions: usize,
    has_waited_first: bool,
    has_waited: bool,
}

#[async_trait(?Send)]
impl StreamingDatasetSource for Source {
    fn snapshot(&self) -> &SourceSnapshotReceipt {
        self.inner.snapshot()
    }
    async fn next_event(&mut self) -> Result<SourceEvent, StreamSourceError> {
        if self.partitions == 1 && !self.has_waited_first {
            // Admit window two only after the first complete response body.
            // The graph's producer dependency still orders actual dispatch;
            // neither this gate nor a window boundary closes the connection.
            self.probe.first_response.notified().await;
            self.has_waited_first = true;
        }
        if self.partitions == 2 && !self.has_waited {
            self.probe.admitted.notified().await;
            self.has_waited = true;
            match self.probe.exit {
                Exit::SourceError => {
                    return Err(StreamSourceError::source(
                        aiperf_workloads::streaming::failure::SourceFailureCode::SourceUnavailable,
                    ));
                }
                Exit::LiveStop => {
                    self.stop.control().stop();
                    return std::future::pending().await;
                }
                Exit::Seal | Exit::StopAfterSeal => {}
            }
        }
        let event = self.inner.next_event().await?;
        self.partitions += usize::from(matches!(&event, SourceEvent::Partition(_)));
        Ok(event)
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        self.probe.dropped.store(true, Ordering::SeqCst);
        *self.probe.pipeline_retired.0.lock().unwrap() = true;
        self.probe.pipeline_retired.1.notify_all();
        if matches!(self.probe.exit, Exit::StopAfterSeal) {
            // Pipeline ownership has ended; only the independent graph drain
            // remains. This is a lifecycle latch, not elapsed-time ordering.
            self.stop.control().stop();
        }
    }
}

struct Registry(Arc<Probe>);
impl AIPerfRegistryFactory for Registry {
    fn build(&self) -> Result<AIPerfRegistry, ExtensionError> {
        let mut registry = BuiltinAIPerfRegistryFactory.build()?;
        registry
            .register_stream_source(Arc::new(SourceFactory(self.0.clone())))
            .map_err(|error| ExtensionError::rejected(error.to_string()))?;
        Ok(registry)
    }
}

struct Server {
    address: std::net::SocketAddr,
    done: mpsc::Sender<()>,
    task: Option<std::thread::JoinHandle<usize>>,
}

impl Server {
    fn start(probe: Arc<Probe>) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let (done, stopped) = mpsc::channel();
        let task = std::thread::spawn(move || {
            let deadline = Instant::now() + DEADLINE;
            let mut socket = loop {
                match listener.accept() {
                    Ok((socket, _)) => break socket,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(
                            Instant::now() < deadline,
                            "real graph HTTP admission deadline"
                        );
                        if stopped.recv_timeout(Duration::from_millis(1)).is_ok() {
                            return 0;
                        }
                    }
                    Err(error) => panic!("HTTP accept: {error}"),
                }
            };
            socket.set_read_timeout(Some(DEADLINE)).unwrap();
            socket.set_write_timeout(Some(DEADLINE)).unwrap();
            let mut byte = [0];
            let mut first_correlation = None;
            for ordinal in 0..2 {
                let mut headers = Vec::new();
                while !headers.ends_with(b"\r\n\r\n") {
                    socket.read_exact(&mut byte).unwrap();
                    headers.push(byte[0]);
                    assert!(headers.len() < 65536);
                }
                let headers = String::from_utf8(headers).unwrap();
                let correlation = headers
                    .lines()
                    .find_map(|line| {
                        let (key, value) = line.split_once(':')?;
                        key.eq_ignore_ascii_case("x-session-affinity")
                            .then(|| value.trim().to_owned())
                    })
                    .expect("native source conversation affinity header");
                assert!(!correlation.is_empty());
                if let Some(first) = &first_correlation {
                    assert_eq!(&correlation, first, "same source session across windows");
                } else {
                    first_correlation = Some(correlation);
                }
                let length: usize = headers
                    .lines()
                    .find_map(|line| {
                        let (key, value) = line.split_once(':')?;
                        key.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse().unwrap())
                    })
                    .unwrap();
                assert!(length < 65536);
                let mut body = vec![0; length];
                socket.read_exact(&mut body).unwrap();
                let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert!(!body["messages"].as_array().unwrap().is_empty());
                let is_streaming = body["stream"].as_bool().expect("authored wire stream flag");
                if ordinal == 1 {
                    probe.admitted.notify_one();
                    if matches!(probe.exit, Exit::Seal) {
                        let (retired, _) = probe
                            .pipeline_retired
                            .1
                            .wait_timeout_while(
                                probe.pipeline_retired.0.lock().unwrap(),
                                DEADLINE,
                                |retired| !*retired,
                            )
                            .unwrap();
                        assert!(
                            *retired,
                            "source/pipeline retirement latch before second reply"
                        );
                        reply(&mut socket, is_streaming);
                    }
                    // Stop/error cases never send a second response: the actual
                    // parked client future must retire without remote completion.
                } else {
                    reply(&mut socket, is_streaming);
                    probe.first_response.notify_one();
                }
            }
            // No second accept: both real windows must use this healthy socket.
            // Terminal owner/runtime teardown must eventually close it, even
            // when the second response is parked and graph work is aborted.
            match socket.read(&mut byte) {
                Ok(0) => {}
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted
                    ) => {}
                other => panic!("terminal native HTTP socket did not retire: {other:?}"),
            }
            assert!(
                matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock),
                "continuing windows must not create a replacement connection"
            );
            2
        });
        Self {
            address,
            done,
            task: Some(task),
        }
    }
    fn finish(mut self) -> usize {
        let _ = self.done.send(());
        self.task
            .take()
            .unwrap()
            .join()
            .expect("HTTP admission/cancellation server")
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.done.send(());
        if let Some(task) = self.task.take() {
            let _ = task.join();
        }
    }
}

fn reply(socket: &mut std::net::TcpStream, is_streaming: bool) {
    // Recorded TTFT authors the graph node's mode independently of the endpoint default.
    let (content_type, body) = if is_streaming {
        (
            "text/event-stream",
            concat!(
                "data: {\"id\":\"r\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
                "data: {\"id\":\"r\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"id\":\"r\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":1,\"total_tokens\":17}}\n\n",
                "data: [DONE]\n\n"
            ),
        )
    } else {
        (
            "application/json",
            r#"{"id":"r","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":16,"completion_tokens":1,"total_tokens":17}}"#,
        )
    };
    write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}", body.len()).unwrap();
    socket.flush().unwrap();
}

fn execute(exit: Exit) {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("source");
    let artifacts = scratch.path().join("artifacts");
    std::fs::create_dir(&source).unwrap();
    std::fs::create_dir(&artifacts).unwrap();
    for ordinal in 0..2 {
        let record = json!({"schema":"dynamo.request.trace.v1", "event_type":"request_end",
        "event_time_unix_ms":1000 + ordinal, "agent_context":{"session_id":"graph-owner"},
        "request":{"request_id":format!("r-{ordinal}"), "model":"mock", "input_tokens":16, "output_tokens":1,
            "total_time_ms":0.0,"ttft_ms":0.0,
            "replay":{"trace_block_size":16,"input_length":16,"input_sequence_hashes":[123456789_i64 + ordinal]}}});
        let mut file = std::fs::File::create(source.join(format!("{ordinal:03}.jsonl"))).unwrap();
        writeln!(file, "{record}").unwrap();
        drop(file);
    }
    let probe = Arc::new(Probe {
        admitted: tokio::sync::Notify::new(),
        first_response: tokio::sync::Notify::new(),
        pipeline_retired: (Mutex::new(false), Condvar::new()),
        dropped: AtomicBool::new(false),
        exit,
    });
    let server = Server::start(probe.clone());
    let application = Application::new(
        format!("blake3:{}", "1".repeat(64)),
        &Registry(probe.clone()),
        native_execution_factories(),
        Arc::new(BuiltinRunnerGraphInputAdapterResolver::new()),
        Arc::new(BuiltinRunnerDatasetInputAdapterResolver::new()),
        Arc::new(
            aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new(),
        ),
    )
    .unwrap();
    let mut endpoint = aiperf_core::config::model::endpoint::Endpoint::materialized(
        "chat",
        vec![format!("http://{}/v1", server.address)],
    );
    endpoint.streaming = false;
    // Both windows belong to one continuing source session. The second real
    // request must reuse the first window's still-healthy physical connection.
    endpoint.connection_reuse =
        aiperf_core::model::exchange::measure::ConnectionReuseStrategy::StickyUserSessions;
    let run = serde_json::from_value(json!({"benchmark_id":"graph-owner", "artifact_dir":artifacts,
        "cfg":{"models":{"strategy":"round_robin","items":[{"name":"mock"}]},
            "endpoint":serde_json::to_value(endpoint).unwrap(), "transport":{"type":"http"},
            "tokenizer":{"name":"builtin","revision":"main","trust_remote_code":false,"apply_chat_template":false},
            "dataset_streams":{"reliability":serde_json::to_value(aiperf_core::config::model::dataset_stream::StreamingReliabilityPolicy::default()).unwrap(),
                "items":[{"id":"replay","source":{"id":"graph_lifecycle_local","config":{
                    "root":source,"mode":{"kind":"finite"},"suffix":".jsonl","max_partition_bytes":1048576,"max_scan_entries":16}},
                    "format":{"id":"streaming_dynamo_trace","config":{"max_record_bytes":65536,"max_chunk_bytes":4096,"max_block_hashes_per_record":64,"max_block_size":256,"max_input_length":1048576}},
                    "session_program":{"id":"streaming_trie","config":{"window_size":1,"graph_dispatch":true}},
                    "limits":{"acquired_partitions":4,"decoded_fragments":8,"decoded_bytes":1048576,"state_memory":4194304,"state_disk":2097152,"batch_freeze_interval_ms":2000}}]},
            "shadow_replay":{"stream":"replay","actions":{"request":{"id":"scheduled_request"}},"time":{"mode":"relative"},"ordering":{"watermark":"source_order","late":"drop"},"overload":{"mode":"backpressure"}},
            "phases":[{"name":"profiling","kind":"profiling","type":"concurrency","exclude_from_results":false,"seamless":false,"requests":2,"concurrency":1}]},
        "cli_command":null,"label":"","random_seed":42,"planned_replay_traces":[],"sweep_id":null,"trial":0,"variation":null,"variables":{}})).unwrap();
    let result = application.handle_v2(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run,
        },
        &Sequencer::new(),
        None,
    );
    let ResponseV2::Terminal(terminal) = result.response else {
        panic!("production terminal required");
    };
    let terminal = serde_json::to_value(terminal).unwrap();
    assert_eq!(
        server.finish(),
        2,
        "two production windows shared one socket before terminal retirement"
    );
    assert!(
        probe.dropped.load(Ordering::SeqCst),
        "actual source owner dropped before operation returns"
    );
    if matches!(exit, Exit::SourceError) {
        assert_eq!(result.exit_code, 1, "{terminal:#}");
        assert_eq!(terminal["outcome"], "failed", "{terminal:#}");
        assert!(
            terminal.to_string().contains("SourceUnavailable"),
            "original source failure must not become cancellation: {terminal:#}"
        );
    } else {
        if matches!(exit, Exit::Seal) {
            assert_eq!(result.exit_code, 0, "{terminal:#}");
            assert_eq!(terminal["outcome"], "succeeded", "{terminal:#}");
            assert_eq!(
                terminal["run_metadata"]["streaming_terminal_reason"], "Sealed",
                "{terminal:#}"
            );
        } else {
            assert_eq!(result.exit_code, 130, "{terminal:#}");
            assert_eq!(terminal["outcome"], "cancelled", "{terminal:#}");
            assert_eq!(
                terminal["run_metadata"]["streaming_terminal_reason"], "Cancelled",
                "{terminal:#}"
            );
        }
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(artifacts.join("aiperf-v2.json")).unwrap())
                .unwrap();
        let errors = usize::from(!matches!(exit, Exit::Seal));
        for (metric, statistic, expected) in [
            ("request_count", "total", 2 - errors),
            ("error_request_count", "total", errors),
            ("completed_request_count", "value", 2),
        ] {
            let actual = report["metrics"][metric]["series"][0]["stats"][statistic].as_f64();
            if expected == 0 {
                assert!(
                    actual.is_none() || actual == Some(0.0),
                    "zero counter may be absent: {metric}={actual:?}"
                );
            } else {
                assert_eq!(actual, Some(expected as f64), "{metric}: {report}");
            }
        }
    }
}

#[test]
fn production_graph_two_window_seal_waits_for_the_second_http_reply() {
    execute(Exit::Seal);
}

#[test]
fn production_graph_phase_stop_cancels_a_parked_http_request() {
    execute(Exit::LiveStop);
}

#[test]
fn production_graph_source_error_aborts_before_propagating_failure() {
    execute(Exit::SourceError);
}

#[test]
fn production_graph_stop_after_pipeline_seal_does_not_wait_for_http_response() {
    execute(Exit::StopAfterSeal);
}
