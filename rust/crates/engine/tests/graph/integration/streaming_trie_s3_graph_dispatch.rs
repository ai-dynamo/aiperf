// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end proof that `streaming_trie`'s graph-dispatch path honors a real
//! cross-window firing-gate delay, over a real S3-backed source and a real
//! `aiperf-mock-server` HTTP endpoint.
//!
//! Two `dynamo.request.trace.v1` records are read from one manifest-sealed S3
//! object with `window_size: 1`, forcing two separate `run_window` calls (and
//! therefore two separate `TraceExecutor::extend_window` calls). The second
//! record's `event_time_unix_ms` is far enough after the first record's
//! recorded completion that `build_interval_edges_for_target`
//! (`workloads/src/graph/recorded_trace/trie/timing.rs`) discovers a genuine causal edge
//! between them from pure temporal ordering alone — the two records use
//! different `agent_context.session_id` values, so nothing about shared
//! chain/session identity or block-hash matching is doing the work.
//!
//! The load-bearing assertion compares the mock server's
//! `RequestCapture::received_at` (a real monotonic `Instant`, populated only
//! when `--request-capture-capacity` capture is enabled) for both requests:
//! the second request must arrive measurably later than the first, by
//! approximately the configured firing-gate delay. A test that only checked
//! "both requests were dispatched" would pass even if the firing-gate delay
//! collapsed to zero, which is exactly the regression this guards against.
#![cfg(feature = "streaming-s3")]

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::net::{SocketAddr, TcpListener};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;

use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::catalog::WorkloadDescriptor;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::ProgramBuilder;
use aiperf_engine::graph::streaming_graph_dispatch::build_graph_window_sink;
use aiperf_mock_server::app::AppState;
use aiperf_mock_server::{MockServerConfig, RequestCapture, build_router};
use aiperf_workloads::streaming::action::{
    ActionCancelReceipt, ActionDrainReceipt, ActionExecutionCancelReceiver, ActionExecutionError,
    ActionExecutionEvent, ActionHandleId, DatasetActionSchema, OrderedDatasetAction,
    PreparedStreamingActionBinding, StreamingActionBindingSet, StreamingActionDriver,
    StreamingActionDriverControl, StreamingActionDriverControlOps, StreamingActionHost,
    StreamingActionSubmitter, SubmittedAction, action_execution_control, canonical_action_schema,
};
use aiperf_workloads::streaming::budget::{BudgetLimits, StreamingResourceBudget};
use aiperf_workloads::streaming::format::{
    StreamingDatasetFormatFactory, StreamingFormatPrepareContext,
};
use aiperf_workloads::streaming::formats::streaming_dynamo::StreamingDynamoFormatFactory;
use aiperf_workloads::streaming::identity::{
    ContentDigest, ImmutableObjectIdentity, LogicalReplayRunId,
};
use aiperf_workloads::streaming::placement::local_placement_binding;
use aiperf_workloads::streaming::progress::StreamRunIdentity;
use aiperf_workloads::streaming::reliability::{
    OrdinaryStreamingIssue, StreamingIssueReportError, StreamingIssueReportStatus,
    StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
};
use aiperf_workloads::streaming::session::trie::StreamingTrieProgramFactory;
use aiperf_workloads::streaming::session::{
    StreamingSessionPrepareContext, StreamingSessionProgramFactory,
};
use aiperf_workloads::streaming::source::{AcquisitionBudget, streaming_stop_channel};
use aiperf_workloads::streaming::sources::s3::{
    PreparedS3Policy, S3_SOURCE_DESCRIPTOR, S3Source, S3SourceConfig, validate_s3_policy,
};
use aiperf_workloads::streaming::sources::s3_client::{
    S3Client, S3ClientError, S3GetRequest, S3HeadRequest, S3ListPage, S3ListRequest,
    S3ListedObject, S3ObjectBody, S3ObjectMetadata, S3ObjectReader,
};
use aiperf_workloads::streaming::unit::DatasetActionKind;
use serde_json::{json, value::RawValue};
use {
    aiperf_engine::request::streaming_pipeline::PreparedStreamingComponents,
    aiperf_engine::request::streaming_pipeline::StreamingPhaseContext,
    aiperf_engine::request::streaming_pipeline::StreamingPipeline,
    aiperf_engine::request::streaming_pipeline::StreamingPipelineLimits,
};

use crate::graph_integration::graph_endpoint_sink;
use graph_endpoint_sink::prepared_chat_runtime;

// ---------------------------------------------------------------------------
// In-memory S3 provider (verbatim pattern from `streaming_s3_source.rs`).
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct FakeGeneration {
    body: Vec<u8>,
    etag: Option<String>,
    version: Option<String>,
}

#[derive(Default)]
struct FakeState {
    current: std::collections::BTreeMap<String, FakeGeneration>,
    page_size: u16,
}

#[derive(Default)]
struct FakeS3Client {
    state: RefCell<FakeState>,
}

impl std::fmt::Debug for FakeS3Client {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("FakeS3Client").finish()
    }
}

impl FakeS3Client {
    fn new() -> Rc<Self> {
        Rc::new(Self {
            state: RefCell::new(FakeState {
                page_size: 1_000,
                ..FakeState::default()
            }),
        })
    }

    fn put_unversioned(&self, key: &str, body: &[u8], etag: &str) {
        self.state.borrow_mut().current.insert(
            key.to_owned(),
            FakeGeneration {
                body: body.to_vec(),
                etag: Some(etag.to_owned()),
                version: None,
            },
        );
    }

    fn seal_manifest(&self, keys: &[&str]) {
        let body = keys.join("\n").into_bytes();
        self.put_unversioned("_MANIFEST", &body, "etag-manifest");
    }
}

#[async_trait(?Send)]
impl S3Client for FakeS3Client {
    async fn list_page(&self, request: S3ListRequest) -> Result<S3ListPage, S3ClientError> {
        let state = self.state.borrow();
        let after = request
            .continuation_token
            .clone()
            .or_else(|| request.start_after.clone());
        let limit = usize::from(request.max_keys.min(state.page_size)).max(1);
        let mut objects = Vec::new();
        let mut next_continuation_token = None;
        for (key, generation) in &state.current {
            if let Some(prefix) = request.prefix.as_deref()
                && !key.starts_with(prefix)
            {
                continue;
            }
            if after.as_deref().is_some_and(|bound| key.as_str() <= bound) {
                continue;
            }
            if objects.len() == limit {
                next_continuation_token = objects
                    .last()
                    .map(|object: &S3ListedObject| object.key.clone());
                break;
            }
            objects.push(S3ListedObject {
                key: key.clone(),
                size_bytes: generation.body.len() as u64,
                etag: generation.etag.clone(),
                version_id: generation.version.clone(),
            });
        }
        Ok(S3ListPage {
            objects,
            next_continuation_token,
        })
    }

    async fn get_version(&self, request: S3GetRequest) -> Result<S3ObjectBody, S3ClientError> {
        let state = self.state.borrow();
        let generation = state
            .current
            .get(&request.key)
            .cloned()
            .ok_or(S3ClientError::NotFound)?;
        let served = match request.range {
            Some(range) => {
                let start = usize::try_from(range.offset).map_err(|_| S3ClientError::Malformed)?;
                let end = usize::try_from(range.end)
                    .map_err(|_| S3ClientError::Malformed)?
                    .min(generation.body.len());
                generation.body.get(start..end).unwrap_or_default().to_vec()
            }
            None => generation.body.clone(),
        };
        Ok(S3ObjectBody {
            etag: generation.etag,
            version_id: generation.version,
            content_length: Some(served.len() as u64),
            reader: Box::new(FakeReader {
                remaining: Bytes::from(served),
            }),
        })
    }

    async fn head_version(
        &self,
        request: S3HeadRequest,
    ) -> Result<S3ObjectMetadata, S3ClientError> {
        let state = self.state.borrow();
        let generation = state
            .current
            .get(&request.key)
            .cloned()
            .ok_or(S3ClientError::NotFound)?;
        if let Some(expected) = request.if_match_etag.as_deref()
            && generation
                .etag
                .as_deref()
                .map(|etag| etag.trim_matches('"'))
                != Some(expected.trim_matches('"'))
        {
            return Err(S3ClientError::PreconditionFailed);
        }
        Ok(S3ObjectMetadata {
            etag: generation.etag,
            version_id: generation.version,
            content_length: Some(generation.body.len() as u64),
        })
    }

    fn invalidate_credentials(&self) {}
}

struct FakeReader {
    remaining: Bytes,
}

#[async_trait(?Send)]
impl S3ObjectReader for FakeReader {
    async fn next_chunk(
        &mut self,
        max_bytes: std::num::NonZeroUsize,
    ) -> Result<Option<Bytes>, S3ClientError> {
        if self.remaining.is_empty() {
            return Ok(None);
        }
        let take = max_bytes.get().min(self.remaining.len());
        Ok(Some(self.remaining.split_to(take)))
    }
}

// ---------------------------------------------------------------------------
// Reliability reporter: accepts and discards every issue.
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Inert action host: `graph_dispatch: true` means `streaming_trie` never
// emits a flat `DatasetActionV1::Request`, so this binding is present only to
// satisfy `StreamingActionHost::new`'s schema-set proof and never fires.
// (Verbatim pattern from `streaming_pipeline_eviction.rs::fake_action_host`.)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct InertActionShared {
    receivers: RefCell<Vec<ActionExecutionCancelReceiver>>,
}

struct InertActionSubmitter {
    schema: DatasetActionSchema,
    shared: Rc<InertActionShared>,
}

#[async_trait(?Send)]
impl StreamingActionSubmitter for InertActionSubmitter {
    fn accepted_schema(&self) -> DatasetActionSchema {
        self.schema.clone()
    }

    async fn submit(
        &mut self,
        _action: OrderedDatasetAction,
    ) -> Result<SubmittedAction, ActionExecutionError> {
        let (control, receiver) = action_execution_control();
        self.shared.receivers.borrow_mut().push(receiver);
        Ok(SubmittedAction {
            handle_id: ActionHandleId::new(0),
            control,
        })
    }
}

struct InertActionDriver;

#[async_trait(?Send)]
impl StreamingActionDriver for InertActionDriver {
    async fn next_event(&mut self) -> Result<ActionExecutionEvent, ActionExecutionError> {
        std::future::pending().await
    }

    async fn drain(&mut self) -> Result<ActionDrainReceipt, ActionExecutionError> {
        Ok(ActionDrainReceipt {
            submitted: 0,
            terminal: 0,
            digest: ContentDigest::from_bytes([0; 32]),
        })
    }
}

struct InertActionControl;

#[async_trait(?Send)]
impl StreamingActionDriverControlOps for InertActionControl {
    fn stop_issuing(&self) {}

    fn cancel_pending(&self) {}

    async fn cancel_inflight(&self) -> Result<ActionCancelReceipt, ActionExecutionError> {
        Ok(ActionCancelReceipt {
            cancelled: 0,
            digest: ContentDigest::from_bytes([0; 32]),
        })
    }
}

fn inert_action_host(run: StreamRunIdentity) -> StreamingActionHost {
    let schema = canonical_action_schema(DatasetActionKind::Request);
    let shared = Rc::new(InertActionShared::default());
    let binding = PreparedStreamingActionBinding {
        submitter: Box::new(InertActionSubmitter {
            schema: schema.clone(),
            shared,
        }),
        driver: Box::new(InertActionDriver),
        control: StreamingActionDriverControl::new(InertActionControl),
    };
    let mut set = StreamingActionBindingSet::new();
    set.insert(binding).expect("single binding");
    let mut schemas = BTreeSet::new();
    schemas.insert(schema);
    let (host, _controls) = StreamingActionHost::new(run, &schemas, set, budget(8, 8192))
        .expect("bound inert action host");
    host
}

// ---------------------------------------------------------------------------
// Real in-process mock server (not a subprocess): request capture is only
// readable through `AppState::request_captures`, which requires the same
// process. Pattern adapted from `mock-server/tests/integration.rs`.
// ---------------------------------------------------------------------------

async fn spawn_mock() -> (SocketAddr, Arc<AppState>, tokio::task::JoinHandle<()>) {
    let config = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    }
    .apply_flags();
    let std_listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = std_listener.local_addr().expect("local addr");
    drop(std_listener);
    let state = aiperf_mock_server::app::build_state(config).expect("mock-server state builds");
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("bind tokio listener");
    let bound = listener.local_addr().expect("bound addr");
    let handle = tokio::spawn(async move {
        axum::serve(listener, app.into_make_service())
            .await
            .expect("mock server exited");
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    (bound, state, handle)
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

/// Firing-gate delay the fixture is designed to produce: record 2's
/// `event_time_unix_ms` (2200) minus record 1's recorded end
/// (`event_time_unix_ms` 0 + `total_time_ms` 200 = 200ms), i.e. 2.0 seconds.
const EXPECTED_GATE_DELAY: Duration = Duration::from_millis(2_000);
/// Narrow tolerance around the expected delay, mirroring
/// `graph/src/executor.rs`'s delay-assertion test convention.
const DELAY_TOLERANCE: Duration = Duration::from_millis(600);
/// Both fixture records author `replay.input_length: 16`, which the trie
/// lowerer writes onto each node as `metadata["input_tokens"]`.
const AUTHORED_INPUT_TOKENS: u64 = 16;

fn trace_jsonl() -> Vec<u8> {
    let record_1 = json!({
        "schema": "dynamo.request.trace.v1",
        "event_type": "request_end",
        "event_time_unix_ms": 0,
        "agent_context": {"session_id": "sess-a"},
        "request": {
            "request_id": "req-1",
            "model": "gpt2",
            "input_tokens": 16,
            "output_tokens": 4,
            "total_time_ms": 200.0,
            "ttft_ms": 10.0,
            "replay": {
                "trace_block_size": 16,
                "input_length": 16,
                "input_sequence_hashes": [111_111_111]
            }
        }
    });
    let record_2 = json!({
        "schema": "dynamo.request.trace.v1",
        "event_type": "request_end",
        "event_time_unix_ms": 2_200,
        "agent_context": {"session_id": "sess-b"},
        "request": {
            "request_id": "req-2",
            "model": "gpt2",
            "input_tokens": 16,
            "output_tokens": 4,
            "total_time_ms": 50.0,
            "ttft_ms": 10.0,
            "replay": {
                "trace_block_size": 16,
                "input_length": 16,
                "input_sequence_hashes": [222_222_222]
            }
        }
    });
    let mut body = serde_json::to_vec(&record_1).expect("record 1 encodes");
    body.push(b'\n');
    body.extend(serde_json::to_vec(&record_2).expect("record 2 encodes"));
    body.push(b'\n');
    body
}

fn budget(max_items: usize, max_bytes: usize) -> StreamingResourceBudget {
    StreamingResourceBudget::new(BudgetLimits {
        max_items,
        max_bytes,
    })
    .expect("valid budget limits")
}

fn run_identity() -> StreamRunIdentity {
    StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x71; 32]))
}

fn s3_policy() -> PreparedS3Policy {
    let config: S3SourceConfig = serde_json::from_value(json!({
        "bucket": "bench",
        "policy": {"mode": "manifest", "manifest_suffix": "_MANIFEST", "is_finite": true},
        "page_max_keys": 1000,
        "max_pages_per_pass": 8,
        "max_unsealed_generations": 64,
        "max_attempts": 2,
        "base_backoff_ns": 1_000,
        "max_backoff_ns": 8_000,
        "poll_interval_ns": 1_000_000
    }))
    .expect("authored S3 configuration decodes");
    validate_s3_policy(config).expect("authored S3 policy validates")
}

fn raw_config(value: serde_json::Value) -> Box<RawValue> {
    RawValue::from_string(value.to_string()).expect("valid raw config")
}

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

#[test]
fn window_2_dependent_request_arrives_after_configured_firing_gate_delay() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build test runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, run());
}

async fn run() {
    let (addr, mock_state, _mock_handle) = spawn_mock().await;
    let base_url = format!("http://{addr}");

    let client = FakeS3Client::new();
    client.put_unversioned("trace.jsonl", &trace_jsonl(), "etag-trace");
    client.seal_manifest(&["trace.jsonl"]);

    let run = run_identity();
    let clock = RealClock::new();
    let (stop_control, stop_receiver) = streaming_stop_channel();

    let source = S3Source::with_client(
        client,
        s3_policy(),
        run,
        StreamingIssueReporterHandle::new(SilentReporter),
        clock.clone(),
        stop_receiver.clone(),
    );

    let acquisition = AcquisitionBudget::new(budget(64, 1 << 20), budget(64, 1 << 20));
    let fragment_budget = budget(64, 1 << 20);
    let stream_semantic_digest = ContentDigest::from_bytes([0x72; 32]);

    let dynamo_factory = StreamingDynamoFormatFactory::for_replay();
    let format_authored = raw_config(json!({
        "max_record_bytes": 65_536,
        "max_chunk_bytes": 65_536,
        "max_block_hashes_per_record": 8,
        "max_block_size": 1024,
        "max_input_length": 4096
    }));
    let format_config = dynamo_factory
        .validate(&format_authored, &S3_SOURCE_DESCRIPTOR)
        .expect("dynamo format config validates");
    let format = dynamo_factory
        .prepare(
            format_config,
            &StreamingFormatPrepareContext {
                run,
                stream_semantic_digest,
                issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
                fragment_budget: fragment_budget.clone(),
                acquisition_budget: acquisition.clone(),
            },
        )
        .expect("dynamo format prepares");

    let trie_factory = StreamingTrieProgramFactory;
    let trie_authored = raw_config(json!({
        "window_size": 1,
        "idle_gap_cap_seconds": null,
        "graph_dispatch": true
    }));
    let test_workload = WorkloadDescriptor {
        id: "streaming_trie_s3_graph_dispatch_test",
        description: "test-only workload descriptor",
    };
    let trie_config = trie_factory
        .validate(&trie_authored, format.descriptor(), &test_workload)
        .expect("trie config validates");
    // `graph_dispatch: true` is already asserted by construction (the JSON
    // literal above); the real proof this test cares about is downstream —
    // whether the pipeline actually dispatches through `graph_window_sink`
    // with the configured firing-gate delay honored, checked below.

    let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
    let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
    let tokenizer = std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());

    // Dispatch goes through the product's prepared-endpoint seam, exactly as
    // `ShadowReplayPreparedOperation` builds it for a real run.
    let endpoint_runtime = prepared_chat_runtime(clock.clone(), &base_url, "gpt2", false);
    let prepared = build_graph_window_sink(
        clock.clone(),
        builder.clone(),
        programs.clone(),
        endpoint_runtime,
        "gpt2",
        run,
        7,
        None,
    )
    .expect("graph window sink builds");
    let mut graph_dispatch_lifecycle = prepared.lifecycle;
    let graph_nodes = prepared.nodes;
    let graph_observer = prepared.observer;

    let session_state_budget = budget(64, 1 << 20);
    let session = trie_factory
        .prepare(
            trie_config,
            &StreamingSessionPrepareContext {
                program_semantic_digest: ContentDigest::from_bytes([0x73; 32]),
                run,
                stream_semantic_digest,
                source_identity: ImmutableObjectIdentity::from_bytes([0x74; 32]),
                session_state_budget,
                issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
                builder: builder.clone(),
                programs: programs.clone(),
                tokenizer,
                graph_window_sink: Some(prepared.sink),
                graph_node_metadata: Some(graph_nodes.clone()),
            },
        )
        .expect("trie session prepares");

    let action = inert_action_host(run);
    let placement = local_placement_binding(usize::MAX, budget(64, 1 << 20));

    let components = PreparedStreamingComponents {
        source: Box::new(source),
        format,
        session,
        action,
        placement,
        acquisition,
    };

    let pipeline_limits = StreamingPipelineLimits {
        decode_batch: aiperf_workloads::streaming::format::DecodeBatchBudget {
            max_fragments: 64,
            max_bytes: 1 << 20,
        },
        max_actions: None,
        max_pending_actions: 16,
        report_drain_interval_ns: 50_000_000,
        freeze_interval_ns: 100_000_000,
    };

    let (pipeline, _control) =
        StreamingPipeline::prepare(run, pipeline_limits, components, stop_control)
            .expect("pipeline prepares");
    let pipeline = pipeline.with_store_builders(builder, programs);

    let reporter =
        aiperf_workloads::streaming::reliability::BudgetOwnedStreamingIssueReporter::new(
            run,
            aiperf_workloads::streaming::reliability::PreparedStreamingIssuePolicy::new([])
                .expect("empty issue policy"),
            budget(64, 1 << 20),
        )
        .expect("issue reporter");

    let result = pipeline
        .run(StreamingPhaseContext {
            clock,
            reporter: Box::new(reporter),
            stop: stop_receiver.clone(),
        })
        .await
        .map_err(|error| anyhow::anyhow!("streaming pipeline: {error:?}"));
    // Use the production lifecycle over the exact graph executor, before
    // inspecting measurements or propagating the pipeline's failure.
    let _outcome = graph_dispatch_lifecycle
        .finish(result, stop_receiver)
        .await
        .expect("pipeline and physical graph dispatch complete");

    let captures = mock_state.request_captures();
    assert_eq!(
        captures.len(),
        2,
        "expected exactly two dispatched chat-completions requests, got {captures:?}"
    );

    let mut by_body: Vec<&RequestCapture> = captures.iter().collect();
    by_body.sort_by_key(|capture| capture.received_at);
    let (first, second) = (by_body[0], by_body[1]);

    assert_eq!(first.route, "/v1/chat/completions");
    assert_eq!(second.route, "/v1/chat/completions");
    assert!(!first.body.is_empty());
    assert!(!second.body.is_empty());

    // Load-bearing assertion: the second (causally dependent) request must
    // have arrived measurably later than the first, by approximately the
    // fixture's configured firing-gate delay -- not merely "later than
    // zero", which would also pass if the gate collapsed entirely.
    let measured = second.received_at.duration_since(first.received_at);
    let lower = EXPECTED_GATE_DELAY.saturating_sub(DELAY_TOLERANCE);
    let upper = EXPECTED_GATE_DELAY + DELAY_TOLERANCE;
    assert!(
        measured >= lower && measured <= upper,
        "expected the window-2 dependent request to arrive {EXPECTED_GATE_DELAY:?} \
         (+/- {DELAY_TOLERANCE:?}) after the window-1 predecessor's completion; \
         measured {measured:?}"
    );

    // ---- Graph-dispatch correctness properties ----

    // (1) The sink's observer is the only place a graph-dispatched streaming
    // run's measurement lives, and it must survive finalization: the sink calls
    // `record_response` but deliberately never `drain_terminal_record`, which
    // would remove the request from the vector `finish()` walks.
    let summary = graph_observer.finish();
    assert_eq!(
        summary.finite_value(MetricTagId::RequestCount),
        Some(2.0),
        "the graph sink's observer must aggregate both dispatched requests"
    );

    // (2) Authored input tokens come from the node-metadata cache, not from
    // counting the wire body. Assert the cache's authored value and the
    // observer's `Request.input_length`-derived metric agree, and that neither
    // is zero.
    let cached_input_tokens: Vec<u64> = graph_nodes
        .borrow()
        .values()
        .map(|node| {
            node.metadata
                .get("input_tokens")
                .and_then(serde_json::Value::as_u64)
                .expect("each cached node carries an authored input_tokens")
        })
        .collect();
    assert_eq!(
        cached_input_tokens,
        vec![AUTHORED_INPUT_TOKENS, AUTHORED_INPUT_TOKENS],
        "both nodes must carry the fixture's authored input length"
    );
    assert_eq!(
        summary.finite_value(MetricTagId::InputSequenceLength),
        Some(AUTHORED_INPUT_TOKENS as f64),
        "measured input length must be the authored count, not zero"
    );

    // (3) The two records use different `agent_context.session_id` values, so
    // each dispatch must carry its own conversation-derived correlation
    // identity -- not the one run-wide trace instance.
    let correlation = |capture: &RequestCapture| {
        String::from_utf8(
            capture
                .header("X-Correlation-ID")
                .expect("every graph dispatch carries a correlation header")
                .to_vec(),
        )
        .expect("correlation header is UTF-8")
    };
    let (first_id, second_id) = (correlation(first), correlation(second));
    assert_ne!(
        first_id, second_id,
        "two concurrent conversations must not share one session-affinity identity"
    );
    let cached_conversations: BTreeSet<String> = graph_nodes
        .borrow()
        .values()
        .map(|node| {
            node.metadata
                .get("conversation_id")
                .and_then(serde_json::Value::as_str)
                .expect("each cached node carries a conversation_id")
                .to_owned()
        })
        .collect();
    assert_eq!(
        cached_conversations,
        BTreeSet::from([first_id, second_id]),
        "the dispatched correlation ids must be exactly the nodes' conversation ids"
    );
}
