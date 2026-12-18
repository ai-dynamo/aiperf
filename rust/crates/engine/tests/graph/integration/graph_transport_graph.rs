// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end graph dispatch over HTTP through the prepared-endpoint seam.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::drive_real;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint::Handle as SegmentHandle;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::wire::OpenAiChatMessage as Msg;
use aiperf_core::model::graph::model::GraphTracePlan;
use aiperf_core::model::graph::model::{
    ExecutableGraphNode, GraphRecord, GraphTraceProgram, TraceRecord,
};
use aiperf_core::model::graph::model::{START_NODE_ID, StaticEdge};
use aiperf_core::model::graph::segment::intern_message;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::token_accounting::{
    AuthoredInputTokenCounter, RecordTokenAccounting,
};
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use aiperf_core::segment_store::program::{ByteView, ProgramBuilder, PromptItem, SpliceKey};
use aiperf_core::segment_store::segment::SegmentStore;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_engine::graph::execution::integration_support::GraphWorkerProbe;
use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::execution::{LocalGraphTraceExecutionBackend, TraceCompletion};
use aiperf_workloads::graph::input::compile_dag_jsonl_input;
use aiperf_workloads::graph::materialize::SegmentItemsMaterializer;
use aiperf_workloads::graph::policy::{
    AbortTraceNodeFailurePolicy, CancellationNodePolicy, FailFastRunFailurePolicy,
};
use aiperf_workloads::graph::reducers::ChanVal;
use aiperf_workloads::graph::run::TimeBase;
use aiperf_workloads::graph::workload::{GraphTraceSource, GraphWorkload, VecGraphTraceSource};
use aiperf_workloads::timing::{BernoulliFixedDelay, Phase};
use {
    aiperf_engine::graph::execution::GraphCaptureSwitches,
    aiperf_engine::graph::execution::GraphEndpointRuntimeFactory,
    aiperf_engine::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory,
    aiperf_workloads::graph::events::GraphExecutionEvent,
    aiperf_workloads::graph::events::GraphExecutionEventSink,
};

use crate::graph_integration::graph_endpoint_sink;
use graph_endpoint_sink::EndpointGraphSink;
use serde_json::{Value, json};
use uuid::Uuid;

/// A child `aiperf-mock-server` process on a kernel-assigned port, killed on
/// drop.
struct RealMock {
    child: Child,
    base_url: String,
}

/// How long the mock may take to announce its bound listener.
const MOCK_STARTUP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

impl RealMock {
    /// Start the mock on `127.0.0.1:0` and take its port from the listening
    /// announcement carrying the child's own pid. A probe port released for
    /// the child to rebind could be taken in between, and a bare connect
    /// could then reach another test's server.
    ///
    /// This is a local copy of the announced-spawn pattern because the shared
    /// harnesses live in the `aiperf` binary crate and the mock server's own
    /// test support, neither of which this crate can depend on; only the
    /// announcement parser is shared, through the `aiperf-mock-server`
    /// dev-dependency.
    fn spawn() -> Option<RealMock> {
        let bin = mock_binary();
        let mut child = match Command::new(&bin)
            .args(["--host", "127.0.0.1", "--port", "0", "--no-tokenizer"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                eprintln!(
                    "SKIP: cannot launch {}: {e} (set AIPERF_MOCK_RS_BIN)",
                    bin.display()
                );
                return None;
            }
        };
        let pid = child.id();
        let stdout = child.stdout.take().expect("piped mock stdout");
        let (announce, announced) = std::sync::mpsc::channel();
        // Keep draining after the announcement so the mock never blocks on a
        // full stdout pipe; bytes, not `read_line`, so a non-UTF-8 line does
        // not stop the drain.
        std::thread::spawn(move || {
            use std::io::BufRead;
            let mut reader = std::io::BufReader::new(stdout);
            let mut line = Vec::new();
            loop {
                line.clear();
                match reader.read_until(b'\n', &mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
                if let Some(addr) = aiperf_mock_server::listener::parse_listening_announcement(
                    &String::from_utf8_lossy(&line),
                    pid,
                ) {
                    let _ = announce.send(addr);
                }
            }
        });
        let mut mock = RealMock {
            child,
            base_url: String::new(),
        };
        match announced.recv_timeout(MOCK_STARTUP_TIMEOUT) {
            Ok(addr) => {
                mock.base_url = format!("http://{addr}");
                Some(mock)
            }
            Err(error) => {
                eprintln!("SKIP: mock did not announce a listener: {error}");
                None
            }
        }
    }
}

fn mock_binary() -> PathBuf {
    if let Some(path) = std::env::var_os("AIPERF_MOCK_RS_BIN") {
        return PathBuf::from(path);
    }

    let binary_name = format!("aiperf-mock-server{}", std::env::consts::EXE_SUFFIX);
    if let Ok(current_exe) = std::env::current_exe()
        && let Some(profile_dir) = current_exe.parent().and_then(|deps_dir| deps_dir.parent())
    {
        let candidate = profile_dir.join(&binary_name);
        if candidate.is_file() {
            return candidate;
        }
    }

    let target_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target");
    for profile in ["debug", "release"] {
        let candidate = target_dir.join(profile).join(&binary_name);
        if candidate.is_file() {
            return candidate;
        }
    }

    PathBuf::from(binary_name)
}

impl Drop for RealMock {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
struct CountObs {
    admits: AtomicUsize,
    tokens: AtomicUsize,
    completed: AtomicUsize,
    canceled: AtomicUsize,
}
impl RequestObserver for CountObs {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: Uuid, _: i64, _: usize) {
        self.admits.fetch_add(1, Ordering::Relaxed);
    }
    fn on_token(&self, _: Uuid, _: i64) {
        self.tokens.fetch_add(1, Ordering::Relaxed);
    }
    fn on_terminal(&self, _: Uuid, s: ReplayTerminalStatus) {
        if matches!(s, ReplayTerminalStatus::Completed) {
            self.completed.fetch_add(1, Ordering::Relaxed);
        }
        if matches!(s, ReplayTerminalStatus::Canceled) {
            self.canceled.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// One accepted TCP request whose response is intentionally withheld so the
/// graph's post-send cancellation policy must terminate it.
struct HangingHttpServer {
    base_url: String,
}

/// Minimal real TCP/OpenAI-SSE server, so the lowered-DAG test needs no external
/// mock binary. Each response closes its connection, exercising transport
/// re-establishment in a self-contained test.
struct SseHttpServer {
    base_url: String,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl SseHttpServer {
    fn spawn(expected_requests: usize) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let thread = std::thread::spawn(move || {
            for _ in 0..expected_requests {
                let (mut stream, _) = listener.accept().unwrap();
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut request = [0_u8; 32 * 1024];
                let _ = stream.read(&mut request);
                let body = concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
                    "data: [DONE]\n\n"
                );
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                use std::io::Write;
                stream.write_all(response.as_bytes()).unwrap();
            }
        });
        Self {
            base_url: format!("http://{address}"),
            thread: Some(thread),
        }
    }
}

impl Drop for SseHttpServer {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}

impl HangingHttpServer {
    fn spawn() -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(1)));
            let mut bytes = [0_u8; 16 * 1024];
            let _ = stream.read(&mut bytes);
            std::thread::sleep(std::time::Duration::from_millis(250));
        });
        Self {
            base_url: format!("http://{address}"),
        }
    }
}

fn two_node_chain(
    n0_user: SegmentHandle,
    n1_user: SegmentHandle,
    store: &dyn SegmentStore,
) -> GraphRecord {
    let mut programs = ProgramBuilder::default();
    let n0 = programs
        .node(
            None,
            &[PromptItem::Seg(ByteView::new(store, n0_user).unwrap())],
            0,
            0,
            store,
        )
        .unwrap();
    let n1 = programs
        .node(
            None,
            &[
                PromptItem::Splice(SpliceKey(0)),
                PromptItem::Seg(ByteView::new(store, n1_user).unwrap()),
            ],
            0,
            0,
            store,
        )
        .unwrap();
    let mut graph: GraphRecord = serde_json::from_value(json!({
        "state": {
            "c0": {"type": "messages", "reducer": "add_messages"},
            "c1": {"type": "messages", "reducer": "add_messages"}
        },
        "nodes": {
            "n0": {"output": "c0", "program": n0},
            "n1": {"output": "c1", "program": n1,
                   "inputs": [{"channel": "c0", "count": 1}]}
        },
        "edges": [
            {"edge_type": "static", "source": "START", "target": "n0"},
            {"edge_type": "static", "source": "n0", "target": "n1"},
            {"edge_type": "static", "source": "n1", "target": "END"}
        ]
    }))
    .unwrap();
    graph.programs = programs.finish();
    graph.program_channels = Arc::new(vec!["c0".into()]);
    graph
}

#[test]
fn graph_dispatches_over_transport_to_real_mock() {
    let Some(mock) = RealMock::spawn() else {
        return;
    };

    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let mut pool = LayeredSegmentBuilder::new();
    let n0_user = intern_message(&mut pool, &Msg::new("user", "start"), &tokenizer).unwrap();
    let n1_user = intern_message(&mut pool, &Msg::new("user", "continue"), &tokenizer).unwrap();
    let store = Arc::new(pool.freeze().expect("seal test store"));
    let graph = two_node_chain(n0_user, n1_user, store.as_ref());
    let materializer = Rc::new(SegmentItemsMaterializer::new(store));

    let obs = Rc::new(CountObs::default());
    let clock: Rc<dyn Clock> = RealClock::new();
    let sink = Rc::new(EndpointGraphSink::new(
        clock,
        &mock.base_url,
        "gpt2",
        obs.clone(),
        16,
        false,
    ));

    let trace: TraceRecord = serde_json::from_value(json!({"id": "t-1"})).unwrap();

    let result = graph_endpoint_sink::run_trace_with_reports(
        Rc::new(graph),
        trace,
        materializer,
        sink,
        TimeBase::Wall,
    )
    .unwrap();

    assert_eq!(obs.admits.load(Ordering::Relaxed), 2, "two HTTP dispatches");
    assert_eq!(obs.completed.load(Ordering::Relaxed), 2, "both completed");
    assert!(
        obs.tokens.load(Ordering::Relaxed) > 0,
        "real output tokens observed"
    );

    match result.channels.get("c0").and_then(ChanVal::as_value) {
        Some(Value::Array(a)) => {
            assert_eq!(a.len(), 1, "c0 holds n0's assistant reply");
            let reply = a[0]["content"].as_str().unwrap_or("");
            assert!(
                !reply.is_empty(),
                "n0 got a non-empty reply from the mock: {reply:?}"
            );
        }
        other => panic!("c0 should hold assistant messages, got {other:?}"),
    }
    match result.channels.get("c1").and_then(ChanVal::as_value) {
        Some(Value::Array(a)) => {
            assert_eq!(a.len(), 1, "c1 holds n1's assistant reply");
            assert!(!a[0]["content"].as_str().unwrap_or("").is_empty());
        }
        other => panic!("c1 should hold assistant messages, got {other:?}"),
    }
}

#[test]
fn graph_dispatches_over_transport_h2c_to_real_mock() {
    let Some(mock) = RealMock::spawn() else {
        return;
    };

    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let mut pool = LayeredSegmentBuilder::new();
    let n0_user = intern_message(&mut pool, &Msg::new("user", "start"), &tokenizer).unwrap();
    let n1_user = intern_message(&mut pool, &Msg::new("user", "continue"), &tokenizer).unwrap();
    let store = Arc::new(pool.freeze().expect("seal test store"));
    let graph = two_node_chain(n0_user, n1_user, store.as_ref());
    let materializer = Rc::new(SegmentItemsMaterializer::new(store));

    let obs = Rc::new(CountObs::default());
    let clock: Rc<dyn Clock> = RealClock::new();
    let sink = Rc::new(EndpointGraphSink::new(
        clock,
        &mock.base_url,
        "gpt2",
        obs.clone(),
        16,
        true,
    ));

    let trace: TraceRecord = serde_json::from_value(json!({"id": "t-2"})).unwrap();

    let result = graph_endpoint_sink::run_trace_with_reports(
        Rc::new(graph),
        trace,
        materializer,
        sink,
        TimeBase::Wall,
    )
    .unwrap();

    assert_eq!(
        obs.completed.load(Ordering::Relaxed),
        2,
        "both completed over h2c"
    );
    assert!(
        obs.tokens.load(Ordering::Relaxed) > 0,
        "real output tokens over h2c"
    );
    assert!(
        matches!(result.channels.get("c0").and_then(ChanVal::as_value), Some(Value::Array(a)) if !a.is_empty())
    );
}

#[test]
fn lowered_dataset_dag_dispatches_fanout_join_over_real_http() {
    let server = SseHttpServer::spawn(3);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let bundle = runtime.block_on(async {
        compile_dag_jsonl_input(
            GraphInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(json!([
                    {"session_id":"root","turns":[
                        {"messages":[{"role":"user","content":"root-0"}],"spawns":["child"]},
                        {"messages":[{"role":"user","content":"root-1"}]}
                    ]},
                    {"session_id":"child","turns":[
                        {"messages":[{"role":"user","content":"child-0"}]}
                    ]}
                ]))),
                root_limit: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap()
    });
    drop(runtime);
    let program = bundle.programs.into_iter().next().unwrap();
    let trace = program.profiling.trace;
    let graph = Rc::new(program.profiling.graph);
    let materializer = Rc::new(SegmentItemsMaterializer::new(bundle.segments));
    let observer = Rc::new(CountObs::default());
    let clock: Rc<dyn Clock> = RealClock::new();
    let sink = Rc::new(EndpointGraphSink::new(
        clock,
        &server.base_url,
        "gpt2",
        observer.clone(),
        8,
        false,
    ));

    let result = graph_endpoint_sink::run_trace_with_reports(
        graph,
        trace,
        materializer,
        sink,
        TimeBase::Wall,
    )
    .unwrap();
    assert_eq!(observer.admits.load(Ordering::Relaxed), 3);
    assert_eq!(observer.completed.load(Ordering::Relaxed), 3);
    assert!(
        result
            .channels
            .values()
            .filter_map(ChanVal::as_value)
            .any(|value| matches!(value, Value::Array(messages) if !messages.is_empty()))
    );
}

#[test]
fn graph_policy_cancels_real_http_after_send_without_failing_the_run() {
    let server = HangingHttpServer::spawn();
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let mut pool = LayeredSegmentBuilder::new();
    let user = intern_message(&mut pool, &Msg::new("user", "cancel"), &tokenizer).unwrap();
    let store = Arc::new(pool.freeze().expect("seal test store"));
    let mut programs = ProgramBuilder::default();
    let program = programs
        .node(
            None,
            &[PromptItem::Seg(
                ByteView::new(store.as_ref(), user).unwrap(),
            )],
            0,
            0,
            store.as_ref(),
        )
        .unwrap();
    let materializer = Rc::new(SegmentItemsMaterializer::new(store));
    let mut graph: GraphRecord = serde_json::from_value(json!({
        "state": {"out": {"type": "messages", "reducer": "add_messages"}},
        "nodes": {"n0": {"output": "out", "program": program}},
        "edges": [{"source": "START", "target": "n0"}]
    }))
    .unwrap();
    graph.programs = programs.finish();
    let source: Rc<dyn GraphTraceSource> =
        Rc::new(VecGraphTraceSource::new([GraphTraceProgram::static_graph(
            GraphTracePlan {
                graph,
                trace: TraceRecord {
                    id: "cancel-real".into(),
                    graph_ref: None,
                    initial_state: Default::default(),
                },
                arrival_offset_ns: None,
            },
        )]));
    let observer = Rc::new(CountObs::default());
    let clock: Rc<dyn Clock> = RealClock::new();
    let sink = Rc::new(EndpointGraphSink::new(
        clock.clone(),
        &server.base_url,
        "gpt2",
        observer.clone(),
        16,
        false,
    ));
    let cancellation = Rc::new(CancellationNodePolicy::new(
        Box::new(BernoulliFixedDelay::new(Some(100.0), 0.001, RngRoot::new(Some(11))).unwrap()),
        Phase::Profiling,
    ));
    let backend = LocalGraphTraceExecutionBackend::new(clock.clone(), materializer, sink.clone())
        .with_node_policy(cancellation)
        .with_node_failure(Rc::new(AbortTraceNodeFailurePolicy));
    let workload = GraphWorkload::new(clock.clone(), source, Rc::new(backend))
        .with_run_failure(Rc::new(FailFastRunFailurePolicy::default()));
    let report = Rc::new(std::cell::RefCell::new(None));
    let report_slot = report.clone();
    let outcome = drive_real(clock, move |_handle| async move {
        let execution =
            futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(workload.execute()))
                .await
                .map_err(|_| anyhow::anyhow!("graph fixture workload panicked"))
                .and_then(|result| result.map_err(anyhow::Error::new));
        let reporting = sink.seal_reports().await;
        *report_slot.borrow_mut() = Some(match (execution, reporting) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
            (Err(error), Err(report)) => {
                Err(error.context(format!("graph reports also failed: {report:#}")))
            }
        });
    });
    assert!(!outcome.deadlocked);
    let report = report.borrow_mut().take().unwrap().unwrap();
    assert_eq!(report.admitted, 1);
    // Two layers classify a post-send policy cancellation differently. The
    // record settles as an errored RequestCancellationError (499) at the
    // transport boundary, so the observer's record accounting counts it as
    // failed rather than cancelled (oracle parity; see `endpoint_dispatch`'s
    // settlement classification). The graph run report still resolves the
    // trace as cancelled — cancellation is neither errored nor completed
    // — so the run does not fail.
    assert_eq!(report.cancelled, 1);
    assert_eq!(report.failed, 0);
    assert_eq!(observer.canceled.load(Ordering::Relaxed), 0);
    assert_eq!(observer.completed.load(Ordering::Relaxed), 0);
}

// ===== Production `EngineGraphSink` terminal classification =====
//
// The fixture sink above mirrors `graph_execution::node_task`'s reply-status
// tail by hand; the tests below drive the production sink itself (through the
// worker probe, which owns the real backend including the branch-roster
// tally) so the classification cannot silently drift from its test copy.

/// One emitted branch tally: `(spawned, completed, errored, truncated,
/// delayed, joins-suppressed)`.
type BranchTallyRow = (u64, u64, u64, u64, u64, u64);

/// Captures emitted branch tallies for assertion after finalization.
#[derive(Default)]
struct TallyCapture(std::sync::Mutex<Vec<BranchTallyRow>>);

impl GraphExecutionEventSink for TallyCapture {
    fn emit(&self, event: GraphExecutionEvent) -> anyhow::Result<(), TraceError> {
        if let GraphExecutionEvent::BranchTally {
            children_spawned,
            children_completed,
            children_errored,
            children_truncated,
            children_delayed,
            joins_suppressed,
            ..
        } = event
        {
            self.0.lock().unwrap().push((
                children_spawned,
                children_completed,
                children_errored,
                children_truncated,
                children_delayed,
                joins_suppressed,
            ));
        }
        Ok(())
    }
}

/// One lineage-stamped child node, so the production branch roster is
/// non-empty and the trace emits a `BranchTally`.
fn lineage_child_program(trace_id: &str) -> GraphTraceProgram {
    let mut node = crate::graph_integration::graph_report_fixtures::empty_node();
    node.metadata
        .insert("lineage_session".into(), Value::from("child"));
    node.metadata.insert("agent_depth".into(), Value::from(1));
    node.metadata.insert("turn_index".into(), Value::from(0));
    let mut graph = GraphRecord::default();
    Arc::make_mut(&mut graph.nodes).insert("child-turn-0".into(), ExecutableGraphNode::Llm(node));
    graph.edges.push(StaticEdge {
        source: START_NODE_ID.into(),
        target: "child-turn-0".into(),
        delay_after_predecessor_us: None,
        min_start_delay_us: None,
        delay_after_predecessor_start_us: None,
        delay_after_predecessor_first_token_us: None,
    });
    GraphTraceProgram::static_graph(GraphTracePlan {
        graph,
        trace: TraceRecord {
            id: trace_id.into(),
            graph_ref: None,
            initial_state: Default::default(),
        },
        arrival_offset_ns: None,
    })
}

/// Raw TCP server answering every request with an HTTP 500: a real failure the
/// cancellation classification must never absorb.
struct FailingHttpServer {
    base_url: String,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FailingHttpServer {
    fn spawn() -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let thread = std::thread::spawn(move || {
            // Exactly one request: the failing node dispatches once, and the
            // thread must exit on its own so `Drop` never joins a parked
            // accept. The accept is bounded rather than blocking, so a
            // regression that stops the node dispatching fails the test on its
            // assertions instead of hanging here until the job times out.
            listener.set_nonblocking(true).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let mut accepted = None;
            while std::time::Instant::now() < deadline {
                match listener.accept() {
                    Ok(pair) => {
                        accepted = Some(pair);
                        break;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(_) => return,
                }
            }
            let Some((mut stream, _)) = accepted else {
                return;
            };
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let mut request = [0_u8; 16 * 1024];
            let _ = stream.read(&mut request);
            let body = r#"{"error":{"message":"scripted server failure"}}"#;
            let response = format!(
                "HTTP/1.1 500 Internal Server Error\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            use std::io::Write;
            let _ = stream.write_all(response.as_bytes());
        });
        Self {
            base_url: format!("http://{address}"),
            thread: Some(thread),
        }
    }
}

impl Drop for FailingHttpServer {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// One driven production-trace outcome and every emitted `(spawned,
/// completed, errored, truncated, delayed, joins-suppressed)` branch tally.
struct ProductionTraceOutcome {
    execution: Result<TraceCompletion, TraceError>,
    tallies: Vec<BranchTallyRow>,
}

/// Drive one lineage-stamped trace through the production worker backend.
fn drive_production_lineage_trace(
    server_url: String,
    node_policy: Option<Rc<dyn aiperf_workloads::graph::policy::NodeDispatchPolicy>>,
) -> ProductionTraceOutcome {
    let clock: Rc<dyn Clock> = RealClock::new();
    let driven = clock.clone();
    let slot = Rc::new(std::cell::RefCell::new(None));
    let slot_into = slot.clone();
    let outcome = drive_real(driven, move |_handle| {
        let clock: Rc<dyn Clock> = clock;
        async move {
            let origin = clock.now_ns();
            let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
                EndpointRegistry::builtin().unwrap(),
                Arc::new(vec![ValidatedEndpointProfileV2 {
                    profile_id: "default".into(),
                    endpoint_id: EndpointId::new("chat").unwrap(),
                    config: RawEndpointConfig {
                        urls: vec![server_url],
                        streaming: true,
                        use_server_token_count: false,
                        ..RawEndpointConfig::default()
                    },
                    connection_reuse: ConnectionReuseStrategy::Pooled,
                    client: Default::default(),
                    session_header: None,
                }]),
                Some(RecordTokenAccounting::new(
                    Arc::new(TiktokenTokenizer::builtin()),
                    Arc::new(AuthoredInputTokenCounter),
                )),
                Arc::new(
                    aiperf_engine::request::http_execution::HttpNativeExecution::new(Arc::new(
                        aiperf_engine::request::turn_execution::HttpExecutionFactory,
                    )),
                ),
                None,
                GraphCaptureSwitches::default(),
            )
            .unwrap();
            let endpoint_runtime = factory.prepare_worker(clock.clone(), origin, "m").unwrap();
            let events = Arc::new(TallyCapture::default());
            let segments: Arc<dyn SegmentStore> = Arc::new(LayeredSegmentStore::default());
            let mut parts = crate::graph_integration::graph_report_fixtures::worker_parts(
                clock.clone(),
                endpoint_runtime,
                segments,
                origin,
                events.clone(),
            );
            parts.node_policy = node_policy;
            let worker = GraphWorkerProbe::new(parts);
            let trace_id = "production-classification";
            let execution = worker
                .execute_trace(lineage_child_program(trace_id), None)
                .await;
            let finalized = worker
                .finish_trace_reports(trace_id, execution.clone())
                .await;
            finalized.reporting.unwrap();
            let tallies = events.0.lock().unwrap().clone();
            *slot_into.borrow_mut() = Some(ProductionTraceOutcome { execution, tallies });
        }
    });
    assert!(!outcome.deadlocked);
    slot.borrow_mut()
        .take()
        .expect("the driven trace records its outcome")
}

/// A post-send policy cancellation resolves the production trace as cancelled
/// and the branch tally does not mark the session errored — cancellation is
/// neither errored nor completed.
#[test]
fn production_sink_resolves_post_send_policy_cancel_as_cancelled_trace() {
    let server = HangingHttpServer::spawn();
    let cancellation = Rc::new(CancellationNodePolicy::new(
        Box::new(BernoulliFixedDelay::new(Some(100.0), 0.001, RngRoot::new(Some(11))).unwrap()),
        Phase::Profiling,
    ));
    let ProductionTraceOutcome { execution, tallies } =
        drive_production_lineage_trace(server.base_url.clone(), Some(cancellation));
    assert!(
        matches!(execution, Err(TraceError::Cancelled(_))),
        "a policy-cancelled node must resolve the trace as cancelled: {execution:?}"
    );
    assert_eq!(
        tallies,
        vec![(1, 0, 0, 0, 0, 0)],
        "the cancelled child session is spawned but neither completed, errored, nor truncated"
    );
}

/// The same tail must not absorb a real failure: an HTTP 500 still fails the
/// trace and marks the branch session errored.
#[test]
fn production_sink_keeps_http_failure_failed_and_errored() {
    let server = FailingHttpServer::spawn();
    let ProductionTraceOutcome { execution, tallies } =
        drive_production_lineage_trace(server.base_url.clone(), None);
    let Err(error) = &execution else {
        panic!("a 500 must not complete the trace: {execution:?}");
    };
    assert!(
        !matches!(error, TraceError::Cancelled(_)),
        "a real HTTP failure must not resolve as cancelled: {error:?}"
    );
    assert_eq!(
        tallies,
        vec![(1, 0, 1, 0, 0, 0)],
        "the failed child session is spawned and errored, never completed or truncated"
    );
}
