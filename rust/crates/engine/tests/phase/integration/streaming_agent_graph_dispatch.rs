// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Proves the `agent_graph` streaming session program can drive real live HTTP
//! dispatch through the `scheduled_request` streaming action sink.
//!
//! `scheduled_request` accepts `DatasetActionV1::GraphNode` actions (schema
//! `aiperf.action.graph_node.v1`) in addition to `DatasetActionV1::Request`.
//! This test hand-constructs one `agent_graph` session with a single
//! zero-predecessor `Llm` node, drains the resulting `GraphNode` action, and
//! submits it directly through a worker-local `scheduled_request` binding
//! wired to a real `aiperf-mock-server` process. It then feeds the terminal
//! event back into the coordinator so the pending session close finalizes,
//! matching the two-action lifecycle (`graph_node` then `session_terminal`)
//! the program documents. A unit test or summary-only check cannot prove this:
//! only a real endpoint round trip proves the sink's `GraphNode` handling
//! actually reaches the wire.
#![cfg(feature = "streaming")]

use std::cell::RefCell;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::registry::EndpointId;
use aiperf_core::segment_store::layered::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::ProgramBuilder;
use aiperf_engine::transports::http::sink::TransportSink;
use aiperf_workloads::streaming::action::{
    ActionExecutionEvent, ActionTerminalDisposition, ActionTerminalReceipt, OrderedDatasetAction,
    StreamingActionSinkPrepareContext, canonical_action_schema,
};
use aiperf_workloads::streaming::budget::{BudgetLimits, StreamingResourceBudget};
use aiperf_workloads::streaming::failure::SessionCoordinatorError;
use aiperf_workloads::streaming::identity::{
    ContentDigest, GlobalSequence, ImmutableObjectIdentity, LogicalReplayRunId, RunIncarnationId,
    SessionCausalFrontier, StableOrderKey, StableRecordId, StableSessionKey,
};
use aiperf_workloads::streaming::progress::StreamRunIdentity;
use aiperf_workloads::streaming::reliability::{
    OrdinaryStreamingIssue, StreamingIssueReportError, StreamingIssueReportStatus,
    StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
};
use aiperf_workloads::streaming::session::agent_graph::{
    AgentGraphProgramConfig, StreamingAgentGraphCoordinator,
};
use aiperf_workloads::streaming::session::{
    DatasetActionSink, StreamingSessionCoordinator, StreamingSessionPrepareContext,
};
use aiperf_workloads::streaming::unit::{
    DatasetActionKind, ExecutableDatasetAction, GraphNodeFragment, SessionCloseFragment,
    SessionFragmentLease, SessionMutationV1, SourcePosition, StreamingSessionFragment,
    UnitProvenance,
};
use aiperf_workloads::timing::StopConfig;
use async_trait::async_trait;
use smallvec::SmallVec;
use {
    aiperf_engine::request::streaming_action_binding::ReplaySchedule,
    aiperf_engine::request::streaming_action_binding::ScheduledRequestActionSinkFactory,
    aiperf_engine::request::streaming_action_binding::ScheduledRequestWorkerContext,
};

use crate::phase_integration::common;

// ---------------------------------------------------------------------------
// Real mock-server process (mirrors `scheduled_real_mock.rs`'s `RealMock`).
// ---------------------------------------------------------------------------

struct RealMock {
    child: Child,
    base_url: String,
}

impl RealMock {
    fn spawn() -> Option<Self> {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .ok()?
            .local_addr()
            .ok()?
            .port();
        let binary = mock_binary();
        let child = match Command::new(&binary)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--no-tokenizer")
            .arg("--ttft")
            .arg("12")
            .arg("--itl")
            .arg("3")
            .arg("--disable-prefix-cache")
            .arg("--random-seed")
            .arg("7")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => child,
            Err(error) => {
                eprintln!(
                    "SKIP: cannot launch {}: {error} (set AIPERF_MOCK_RS_BIN)",
                    binary.display()
                );
                return None;
            }
        };
        for _ in 0..250 {
            if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                return Some(Self {
                    child,
                    base_url: format!("http://127.0.0.1:{port}"),
                });
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let mut child = child;
        let _ = child.kill();
        eprintln!("SKIP: aiperf-mock-server did not become ready");
        None
    }
}

impl Drop for RealMock {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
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

fn run_local<F: std::future::Future>(future: F) -> F::Output {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, future)
}

// ---------------------------------------------------------------------------
// Session-side test scaffolding (mirrors `session/trie.rs`'s unit tests).
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct SilentReporter;

#[async_trait(?Send)]
impl StreamingIssueReporterEndpoint for SilentReporter {
    async fn report(
        &self,
        _issue: OrdinaryStreamingIssue,
    ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
        Ok(StreamingIssueReportStatus::Accepted)
    }
}

#[derive(Default)]
struct CollectingSink {
    actions: Vec<ExecutableDatasetAction>,
    frontiers: Vec<SessionCausalFrontier>,
}

#[async_trait(?Send)]
impl DatasetActionSink for CollectingSink {
    async fn send_action(
        &mut self,
        action: ExecutableDatasetAction,
    ) -> Result<(), SessionCoordinatorError> {
        self.actions.push(action);
        Ok(())
    }

    async fn advance_causal_frontier(
        &mut self,
        frontier: SessionCausalFrontier,
    ) -> Result<(), SessionCoordinatorError> {
        self.frontiers.push(frontier);
        Ok(())
    }
}

/// Build a `StreamingSessionFragment` carrying one mutation, with a fresh
/// fragment-content lease charged against `budget`.
fn fragment(
    mutation: SessionMutationV1,
    record_id_byte: u8,
    budget: &StreamingResourceBudget,
) -> StreamingSessionFragment {
    let lease =
        SessionFragmentLease::try_from(budget.try_acquire(1, 0).unwrap()).expect("fragment lease");
    StreamingSessionFragment {
        record_id: StableRecordId::from_bytes([record_id_byte; 32]),
        session_key: StableSessionKey::from_bytes([9u8; 32]),
        source_position: SourcePosition::new(u64::from(record_id_byte)),
        source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
        event_time: None,
        stable_tie_break: StableOrderKey::from_bytes([record_id_byte; 32]),
        predecessors: SmallVec::new(),
        mutation,
        provenance: UnitProvenance {
            source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            source_position: SourcePosition::new(u64::from(record_id_byte)),
            format_semantic_digest: ContentDigest::from_bytes([11u8; 32]),
        },
        lease,
    }
}

/// Ingest one zero-predecessor `Llm` node and a pending session close: the
/// coordinator emits exactly the node's action, returned with the coordinator
/// and sink (so a caller can feed the terminal back) and the segment builder
/// the action's request bytes live in.
fn ready_graph_node() -> (
    StreamingAgentGraphCoordinator,
    CollectingSink,
    ExecutableDatasetAction,
    Rc<RefCell<LayeredSegmentBuilder>>,
    Rc<RefCell<ProgramBuilder>>,
) {
    // -- Session side: one node, no predecessors, becomes immediately ready.
    let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
    let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
    let session_state_budget = StreamingResourceBudget::new(BudgetLimits {
        max_items: 16,
        max_bytes: 1 << 16,
    })
    .expect("session state budget");
    let session_context = StreamingSessionPrepareContext {
        program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
        run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
        stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
        source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
        session_state_budget,
        issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
        builder: builder.clone(),
        programs: programs.clone(),
        tokenizer: std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
        graph_window_sink: None,
        graph_node_metadata: None,
    };
    let mut coordinator =
        StreamingAgentGraphCoordinator::new(AgentGraphProgramConfig::default(), &session_context);

    let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
        max_items: 8,
        max_bytes: 1 << 16,
    })
    .expect("fragment budget");
    let mut sink = CollectingSink::default();

    // Declare one Llm-role node (GraphNode mutations always classify as
    // GraphNodeRole::Llm). Its request bytes are the single authored message
    // object `scheduled_request` wraps into `{"messages":[...]}`.
    let node_request = br#"{"role":"user","content":"ping"}"#.to_vec();
    let node_fragment = fragment(
        SessionMutationV1::GraphNode(GraphNodeFragment {
            node_key: "n0".to_owned(),
            request: node_request,
        }),
        7,
        &fragment_budget,
    );
    run_local(coordinator.ingest(node_fragment, &mut sink)).expect("node ingest");
    assert_eq!(
        sink.actions.len(),
        1,
        "a zero-predecessor node is immediately ready"
    );

    // Close the session. The node has not reached terminal yet, so this only
    // records `pending_close_reason`: no terminal action fires until the
    // dispatched node's terminal event is observed below.
    let close_fragment = fragment(
        SessionMutationV1::SessionClose(SessionCloseFragment {
            reason: "done".to_owned(),
        }),
        8,
        &fragment_budget,
    );
    run_local(coordinator.ingest(close_fragment, &mut sink)).expect("close ingest");
    assert_eq!(
        sink.actions.len(),
        1,
        "session close is pending, not yet quiescent"
    );

    let graph_node_action = sink.actions.remove(0);
    (coordinator, sink, graph_node_action, builder, programs)
}

/// Dispatch one ready graph-node action through a real `scheduled_request`
/// binding over HTTP to `base_url`, binding `request_headers` as the prepared
/// endpoint's headers. Returns whether the action was admitted, whether a
/// first token arrived, and its terminal receipt.
fn dispatch_graph_node(
    base_url: &str,
    request_headers: aiperf_core::model::exchange::headers::HeaderList,
    graph_node_action: ExecutableDatasetAction,
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<ProgramBuilder>>,
) -> (bool, bool, ActionTerminalReceipt) {
    // -- Action-sink side: a real `scheduled_request` binding dispatching
    // against the spawned mock over HTTP.
    let clock: Rc<dyn Clock> = RealClock::new();
    let start_ns = clock.now_ns();
    let sink = TransportSink::new_multi(
        clock.clone(),
        start_ns,
        &[base_url.to_owned()],
        "test-model".to_owned(),
        false,
    )
    .expect("build transport sink")
    .with_prepared_endpoints(common::chat_dispatch_table());
    let dispatcher = Rc::new(common::FixtureHttpDispatcher::new(
        sink,
        clock.clone(),
        start_ns,
        "test-model".to_owned(),
    ));
    let scheduled_runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
        clock,
        start_ns,
        dispatcher,
        StopConfig::default(),
        false,
        aiperf_workloads::timing::cancellation::Phase::Profiling,
    );
    let endpoint = TurnEndpoint::Prepared(PreparedEndpointReference {
        key: EndpointKey::from_index(0),
        endpoint_id: EndpointId::new("chat").unwrap(),
    });
    let factory = ScheduledRequestActionSinkFactory::new(ScheduledRequestWorkerContext {
        runtime: scheduled_runtime,
        endpoint,
        request_headers,
        model: Some("test-model".to_owned()),
        incarnation: RunIncarnationId::from_bytes([12u8; 32]),
        builder,
        programs,
        replay_schedule: ReplaySchedule::Relative { duration_ns: None },
        session_lifecycle: None,
    });
    let validated = factory
        .validate_binding(
            &serde_json::value::RawValue::from_string("{}".to_owned()).unwrap(),
            &canonical_action_schema(DatasetActionKind::GraphNode),
        )
        .expect("scheduled_request accepts the graph_node schema");
    let binding_context = StreamingActionSinkPrepareContext {
        binding_semantic_digest: ContentDigest::from_bytes([13u8; 32]),
    };
    let mut prepared = factory
        .prepare(validated, &binding_context)
        .expect("prepare scheduled_request binding");

    let action_id = graph_node_action.action_id();

    // Submit and drain within the *same* LocalSet: `submit()` spawns the real
    // dispatch task via `spawn_local` onto whichever LocalSet is polling it,
    // and a `LocalSet::block_on` call drops any of its own not-yet-finished
    // spawned tasks the moment its own future resolves. Submitting and
    // draining under two separate `run_local` calls silently kills the
    // dispatch task before it ever opens a connection.
    //
    // Drain events until terminal: Admitted -> FirstToken -> Terminal, proving
    // the mock server actually admitted, streamed, and completed a real turn.
    let mut saw_admitted = false;
    let mut saw_first_token = false;
    let terminal = run_local(async {
        prepared
            .submitter
            .submit(OrderedDatasetAction::new(
                GlobalSequence::new(0),
                graph_node_action,
            ))
            .await
            .expect("submit graph node action");

        loop {
            match prepared.driver.next_event().await.expect("driver event") {
                ActionExecutionEvent::Admitted(receipt) => {
                    assert_eq!(receipt.event.action_id, action_id);
                    saw_admitted = true;
                }
                ActionExecutionEvent::FirstToken(receipt) => {
                    assert_eq!(receipt.event.action_id, action_id);
                    saw_first_token = true;
                }
                ActionExecutionEvent::Terminal(receipt) => {
                    assert_eq!(receipt.event.action_id, action_id);
                    return receipt;
                }
                ActionExecutionEvent::SessionUpdate(_) => {}
            }
        }
    });
    (saw_admitted, saw_first_token, terminal)
}

/// The `agent_graph` session program driving one zero-predecessor `Llm` node
/// to real completion through `scheduled_request` against a spawned
/// `aiperf-mock-server`, closing the session once the node reaches terminal.
#[test]
fn agent_graph_graph_node_dispatches_a_real_request_through_scheduled_request() {
    let Some(mock) = RealMock::spawn() else {
        return;
    };
    let (mut coordinator, mut sink, graph_node_action, builder, programs) = ready_graph_node();
    let (saw_admitted, saw_first_token, terminal) = dispatch_graph_node(
        &mock.base_url,
        aiperf_core::model::exchange::headers::HeaderList::new(),
        graph_node_action,
        builder,
        programs,
    );

    assert!(saw_admitted, "the action must be admitted before dispatch");
    assert!(
        saw_first_token,
        "a real streaming completion emits a first-token event"
    );
    assert_eq!(
        terminal.disposition,
        ActionTerminalDisposition::Completed,
        "the mock server must complete the dispatched turn"
    );

    // -- Feed the terminal event back into the coordinator: the node becomes
    // terminal, the session is quiescent, and the pending close finalizes
    // into the second documented action schema.
    run_local(coordinator.observe_execution(ActionExecutionEvent::Terminal(terminal), &mut sink))
        .expect("observe terminal execution");
    assert_eq!(
        sink.actions.len(),
        1,
        "the pending close finalizes into exactly one session_terminal action"
    );
}

/// A `scheduled_request` action sends its bound prepared endpoint's headers:
/// the request carries the bearer credential and the authored
/// header the binding was prepared with. An in-process capture server answers
/// 401, so this needs no mock binary and cannot silently skip.
#[test]
fn scheduled_request_action_sends_the_prepared_endpoint_headers() {
    use std::io::{Read as _, Write as _};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind capture server");
    let address = listener.local_addr().expect("capture server address");
    let (sender, receiver) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept the action request");
        let mut request = Vec::new();
        let mut chunk = [0_u8; 8192];
        let header_end = loop {
            if let Some(end) = request.windows(4).position(|window| window == b"\r\n\r\n") {
                break end;
            }
            let read = stream.read(&mut chunk).expect("read the request headers");
            assert!(read > 0, "the request closed before its headers ended");
            request.extend_from_slice(&chunk[..read]);
        };
        let headers = String::from_utf8_lossy(&request[..header_end]).into_owned();
        let body_len = headers
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
            .map_or(0, |(_, value)| {
                value.trim().parse::<usize>().expect("a numeric length")
            });
        while request.len() < header_end + 4 + body_len {
            let read = stream.read(&mut chunk).expect("read the request body");
            assert!(read > 0, "the request closed before its body ended");
            request.extend_from_slice(&chunk[..read]);
        }
        sender
            .send(headers)
            .expect("hand the header block to the test");
        let body = br#"{"error":"no credential"}"#;
        let response = format!(
            "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream
            .write_all(response.as_bytes())
            .expect("write the response headers");
        stream.write_all(body).expect("write the response body");
    });

    let headers = aiperf_core::model::exchange::headers::HeaderList::from([
        (
            "Authorization".to_owned(),
            "Bearer sk-agent-stream-probe".to_owned(),
        ),
        ("X-Authored-Header".to_owned(), "authored-value".to_owned()),
    ]);
    let (_coordinator, _sink, graph_node_action, builder, programs) = ready_graph_node();
    let (saw_admitted, _, terminal) = dispatch_graph_node(
        &format!("http://{address}"),
        headers,
        graph_node_action,
        builder,
        programs,
    );
    let sent = receiver
        .recv()
        .expect("the action request reached the server");
    server.join().expect("the server served the action request");
    assert!(saw_admitted, "the action was admitted and dispatched");
    assert_ne!(
        terminal.disposition,
        ActionTerminalDisposition::Completed,
        "the scripted 401 does not complete the action"
    );
    let sent: std::collections::BTreeMap<String, String> = sent
        .lines()
        .skip(1)
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_owned()))
        .collect();
    assert_eq!(
        sent.get("authorization").map(String::as_str),
        Some("Bearer sk-agent-stream-probe"),
        "the action carries the bound endpoint credential; sent names: {:?}",
        sent.keys().collect::<Vec<_>>()
    );
    assert_eq!(
        sent.get("x-authored-header").map(String::as_str),
        Some("authored-value"),
        "the action carries the bound endpoint's authored header"
    );
}
