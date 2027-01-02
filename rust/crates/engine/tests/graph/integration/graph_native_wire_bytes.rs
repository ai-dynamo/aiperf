// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native graph warmup and profiling wire-byte contracts.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::RealClock;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::endpoints::{EndpointRegistry, EndpointRegistryBuilder, RawEndpointConfig};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::graph::model::{GraphRecord, GraphTracePlan};
use aiperf_core::model::metrics::Phase;
use aiperf_core::registry::EndpointId;
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};
use aiperf_workloads::input::graph_input::CacheBustTarget;
use bytes::Bytes;
use tokio::sync::mpsc;
use {
    aiperf_engine::graph::execution::GraphCaptureSwitches,
    aiperf_engine::graph::execution::GraphEndpointRuntimeFactory,
    aiperf_engine::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory,
    aiperf_workloads::graph::events::GraphExecutionEvent,
};
use {
    aiperf_engine::graph::execution::integration_support::GraphCacheBustProbe,
    aiperf_engine::graph::execution::integration_support::GraphWorkerProbe,
    aiperf_engine::graph::execution::integration_support::channel_event_sink_for_probe,
};

use crate::graph_integration::graph_report_fixtures::{
    DiscardGraphExecutionEvents, empty_node, worker_parts,
};
use crate::graph_integration::graph_wire_fixtures::{
    AudioCompilationCalls, CompleteTestTrace, ObservedResponsesFactory, OrderedTraceDriverFactory,
    authored_accounting, empty_recorded_program,
};

#[tokio::test(flavor = "current_thread")]
async fn trace_local_warmup_and_profile_emit_exact_native_http_message_bytes() {
    use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
    for has_marker in [false, true] {
        let captured = Arc::new(Mutex::new(Vec::<Bytes>::new()));
        let handler_capture = captured.clone();
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |body: Bytes| {
                let captured = handler_capture.clone();
                async move {
                    captured.lock().unwrap().push(body);
                    (
                        [("content-type", "text/event-stream")],
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n\
                         data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n\
                         data: [DONE]\n\n",
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let clock = RealClock::new();
        let order = Arc::new(Mutex::new(Vec::new()));
        let driver = Arc::new(OrderedTraceDriverFactory(order.clone()));
        let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
            EndpointRegistry::builtin().unwrap(),
            Arc::new(vec![ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("chat").unwrap(),
                config: RawEndpointConfig {
                    urls: vec![format!("http://{address}")],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            }]),
            authored_accounting(),
            Arc::new(
                aiperf_engine::request::http_execution::HttpNativeExecution::new(Arc::new(
                    aiperf_engine::request::turn_execution::HttpExecutionFactory,
                )),
            ),
            None,
            GraphCaptureSwitches {
                raw_enabled: true,
                ..GraphCaptureSwitches::default()
            },
        )
        .unwrap();
        let endpoint_runtime = factory
            .prepare_worker(clock.clone(), 0, "test-model")
            .unwrap();
        let mut pool = LayeredSegmentBuilder::new();
        let original = Bytes::from_static(br#"{ "role" : "user", "content" : "hello" }"#);
        let handle = pool.intern_raw(original.clone()).unwrap();
        let mut programs = ProgramBuilder::new();
        let items = [PromptItem::Seg(pool.view(handle).unwrap())];
        let warmup_root = programs.node(None, &items, 1, 0, &pool).unwrap();
        let profiling_root = programs.node(None, &items, 2, 0, &pool).unwrap();
        let programs = programs.finish();
        let names = Arc::new(Vec::<String>::new());
        let plan = |node_id: &str, root| GraphTracePlan {
            graph: GraphRecord {
                nodes: BTreeMap::from([{
                    let mut node = empty_node();
                    node.max_tokens = Some(1);
                    node.program = root;
                    (node_id.into(), node.into())
                }])
                .into(),
                state: BTreeMap::from([("out".into(), Default::default())]).into(),
                edges: vec![
                    serde_json::from_value(serde_json::json!({
                        "source":"START", "target":node_id
                    }))
                    .unwrap(),
                ],
                programs: programs.clone(),
                program_channels: names.clone(),
                ..GraphRecord::default()
            },
            trace: aiperf_core::model::graph::model::TraceRecord {
                id: "trace-local-http".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        };
        let mut program = empty_recorded_program("trace-local-http");
        program.warmup = Some(plan("warmup", warmup_root));
        program.profiling = plan("profile", profiling_root);
        let store: Arc<dyn SegmentStore> = Arc::new(pool.freeze().unwrap());
        let mut parts = worker_parts(
            clock.clone(),
            endpoint_runtime,
            store,
            123,
            Arc::new(DiscardGraphExecutionEvents),
        );
        parts.trace_driver = driver;
        parts.raw_enabled = true;
        parts.cache_bust = has_marker.then(|| {
            GraphCacheBustProbe::new(
                "native-http-publication".into(),
                CacheBustTarget::FirstTurnPrefix,
                16,
            )
        });
        let marker = parts
            .cache_bust
            .as_ref()
            .and_then(|bust| bust.marker("trace-local-http"));
        let (sender, mut events) = mpsc::unbounded_channel();
        parts.events = channel_event_sink_for_probe(sender);
        let backend = GraphWorkerProbe::new(parts);
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            tokio::task::LocalSet::new().run_until(backend.execute_test_trace(program, None)),
        )
        .await
        .expect("warmup/profile native HTTP completes")
        .unwrap();
        assert_eq!(backend.active_trace_count(), 0);
        assert_eq!(order.lock().unwrap().as_slice(), ["open", "close"]);
        let bodies = captured.lock().unwrap();
        assert_eq!(bodies.len(), 2, "one warmup then one profiling request");
        // Literal raw-byte contract: the marked variant splices the marker
        // into the content token of the ORIGINAL authored bytes; every
        // other byte (spacing, key order) survives verbatim. With no
        // marker, both phases emit the original bytes exactly.
        let expected = if let Some(marker) = &marker {
            let marked = serde_json::to_string(&format!("{marker}hello")).unwrap();
            let spliced =
                std::str::from_utf8(original.as_ref())
                    .unwrap()
                    .replacen("\"hello\"", &marked, 1);
            [b"[".as_slice(), spliced.as_bytes(), b"]"].concat()
        } else {
            [b"[".as_slice(), original.as_ref(), b"]"].concat()
        };
        for body in bodies.iter() {
            let fields: BTreeMap<String, &serde_json::value::RawValue> =
                serde_json::from_slice(body).unwrap();
            assert_eq!(fields["messages"].get().as_bytes(), expected.as_slice());
        }
        if has_marker {
            assert_eq!(bodies[0], bodies[1], "exact native marked HTTP body bytes");
        }
        let mut records = Vec::new();
        while let Ok(event) = events.try_recv() {
            if let GraphExecutionEvent::Record {
                record, node_id, ..
            } = event
            {
                records.push((record, node_id));
            }
        }
        assert_eq!(records.len(), 1, "warmup emits no profiling record");
        let (record, node_id) = &records[0];
        assert_eq!(node_id.as_deref(), Some("profile"));
        assert_eq!(record.ingest.phase, Phase::Profiling);
        assert_eq!(record.ingest.request_index, Some(0));
        assert!(!record.ingest.errored);
        assert_eq!(record.raw.as_ref().unwrap().request_payload, bodies[1]);
        server.abort();
    }
}

/// Non-envelope fallback (chat_embeddings has no program envelope and no
/// compiled-body policy): the exact recorded-raw wires ride the lowered
/// turn through the materialize fallback to the wire in BOTH phases,
/// with real numeric extras (wide/exponent lexemes), escapes and spacing
/// preserved. Marker off exercises the plain program; marker on changes
/// the admitted wires (one marker on the first user message).
#[tokio::test(flavor = "current_thread")]
async fn non_envelope_fallback_emits_exact_raw_wire_bytes_both_phases() {
    use aiperf_core::model::graph::model::LlmRequestSpec;
    use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
    for has_marker in [false, true] {
        let captured = Arc::new(Mutex::new(Vec::<Bytes>::new()));
        let handler_capture = captured.clone();
        let app = axum::Router::new().route(
            "/v1/embeddings",
            axum::routing::post(move |body: Bytes| {
                let captured = handler_capture.clone();
                async move {
                    captured.lock().unwrap().push(body);
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{"object":"embedding","index":0,"embedding":[0.5]}],
                        "usage": {"prompt_tokens":1,"total_tokens":1}
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let clock = RealClock::new();
        let order = Arc::new(Mutex::new(Vec::new()));
        let driver = Arc::new(OrderedTraceDriverFactory(order.clone()));
        let endpoint_runtime = PreparedRunnerGraphEndpointRuntimeFactory::new(
            EndpointRegistry::builtin().unwrap(),
            Arc::new(vec![ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("chat_embeddings").unwrap(),
                config: RawEndpointConfig {
                    urls: vec![format!("http://{address}")],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            }]),
            authored_accounting(),
            Arc::new(
                aiperf_engine::request::http_execution::HttpNativeExecution::new(Arc::new(
                    aiperf_engine::request::turn_execution::HttpExecutionFactory,
                )),
            ),
            None,
            GraphCaptureSwitches {
                raw_enabled: true,
                ..GraphCaptureSwitches::default()
            },
        )
        .unwrap()
        .prepare_worker(clock.clone(), 0, "test-model")
        .unwrap();
        let mut pool = LayeredSegmentBuilder::new();
        // Real numeric extras (wide + exponent), escaped key, spacing.
        let first = Bytes::from_static(
            br#"{ "role" : "user", "content" : "prompt", "meta" : { "id" : 18446744073709551617, "ratio" : 1e2 } }"#,
        );
        let second =
            Bytes::from_static(b"{\"role\":\"user\",\"content\":\"tail\",\"esc\\u005fkey\":\"v\"}");
        let first_handle = pool.intern_raw(first.clone()).unwrap();
        let second_handle = pool.intern_raw(second.clone()).unwrap();
        let mut programs = ProgramBuilder::new();
        let items = [
            PromptItem::Seg(pool.view(first_handle).unwrap()),
            PromptItem::Seg(pool.view(second_handle).unwrap()),
        ];
        let mut node = empty_node();
        node.streaming = false;
        node.max_tokens = Some(1);
        node.request = Some(LlmRequestSpec::raw_messages(None, None, None));
        node.program = programs.node(None, &items, 0, 0, &pool).unwrap();
        let arena = programs.finish();
        let names = Arc::new(Vec::<String>::new());
        let plan = |node_id: &str| GraphTracePlan {
            graph: GraphRecord {
                nodes: BTreeMap::from([(node_id.into(), node.clone().into())]).into(),
                state: BTreeMap::from([("out".into(), Default::default())]).into(),
                edges: vec![
                    serde_json::from_value(serde_json::json!({
                        "source":"START", "target":node_id
                    }))
                    .unwrap(),
                ],
                programs: arena.clone(),
                program_channels: names.clone(),
                ..GraphRecord::default()
            },
            trace: aiperf_core::model::graph::model::TraceRecord {
                id: "fallback-http".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        };
        let mut program = empty_recorded_program("fallback-http");
        program.warmup = Some(plan("warmup"));
        program.profiling = plan("profile");
        let store: Arc<dyn SegmentStore> = Arc::new(pool.freeze().unwrap());
        let mut parts = worker_parts(
            clock.clone(),
            endpoint_runtime,
            store,
            123,
            Arc::new(DiscardGraphExecutionEvents),
        );
        parts.trace_driver = driver;
        parts.raw_enabled = true;
        parts.cache_bust = has_marker.then(|| {
            GraphCacheBustProbe::new(
                "fallback-native".into(),
                CacheBustTarget::FirstTurnPrefix,
                16,
            )
        });
        let marker = parts
            .cache_bust
            .as_ref()
            .and_then(|bust| bust.marker("fallback-http"));
        let (sender, mut events) = mpsc::unbounded_channel();
        parts.events = channel_event_sink_for_probe(sender);
        let backend = GraphWorkerProbe::new(parts);
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            tokio::task::LocalSet::new().run_until(backend.execute_test_trace(program, None)),
        )
        .await
        .expect("fallback native HTTP completes")
        .unwrap();
        let bodies = captured.lock().unwrap();
        assert_eq!(bodies.len(), 2, "one warmup then one profiling request");
        // The marked variant splices the marker into the effective
        // content token of the first user message; the sibling is
        // byte-identical either way.
        let want_first = match &marker {
            Some(marker) => std::str::from_utf8(&first).unwrap().replacen(
                "\"prompt\"",
                &serde_json::to_string(&format!("{marker}prompt")).unwrap(),
                1,
            ),
            None => std::str::from_utf8(&first).unwrap().to_owned(),
        };
        let want_second = std::str::from_utf8(&second).unwrap().to_owned();
        for body in bodies.iter() {
            let fields: BTreeMap<String, &serde_json::value::RawValue> =
                serde_json::from_slice(body).unwrap();
            let items: Vec<Box<serde_json::value::RawValue>> =
                serde_json::from_slice(fields["messages"].get().as_bytes()).unwrap();
            let texts: Vec<&str> = items.iter().map(|item| item.get()).collect();
            assert_eq!(
                texts.as_slice(),
                [want_first.as_str(), want_second.as_str()]
            );
        }
        let mut records = Vec::new();
        while let Ok(event) = events.try_recv() {
            if let GraphExecutionEvent::Record { record, .. } = event {
                records.push(record);
            }
        }
        assert_eq!(records.len(), 1, "warmup emits no profiling record");
        server.abort();
    }
}

/// Responses dialect over raw programs: the endpoint-owned replay-unsafe
/// policy omits a reasoning item while retained messages keep exact
/// authored bytes, in both phases, through the actual compiled route
/// (fully static program: compile counter proves it) and the dispatch
/// fallback (splice-fed program: never statically compiled, formatter
/// counter proves it). The unsafe-with-media receipt association is
/// covered by the selected neighbor responses_audio_reuses_certified_
/// wires_across_caps_and_defers_hot_misses, unchanged.
#[tokio::test(flavor = "current_thread")]
async fn responses_raw_dispatch_omits_replay_unsafe_items_and_keeps_exact_wires() {
    use aiperf_core::model::graph::model::LlmRequestSpec;
    use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};
    for dynamic in [false, true] {
        let captured = Arc::new(Mutex::new(Vec::<Bytes>::new()));
        let handler_capture = captured.clone();
        let app = axum::Router::new().route(
            "/v1/responses",
            axum::routing::post(move |body: Bytes| {
                let captured = handler_capture.clone();
                async move {
                    captured.lock().unwrap().push(body);
                    // Positive reply in the canonical mock-server shape
                    // (mock-server/src/handlers.rs build_responses_response).
                    // A contentless `output: []` 2xx is DESIGNED to
                    // classify Failed — the reduction's "contentless 2xx is
                    // a per-request failure" arm (endpoint_dispatch.rs)
                    // — so a valid success fixture must carry one
                    // content-bearing output item.
                    axum::Json(serde_json::json!({
                        "object": "response",
                        "status": "completed",
                        "output": [{
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok"}],
                        }],
                        "usage": {"input_tokens":1,"output_tokens":1}
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let clock = RealClock::new();
        let order = Arc::new(Mutex::new(Vec::new()));
        let driver = Arc::new(OrderedTraceDriverFactory(order.clone()));
        let calls = Arc::new(AudioCompilationCalls::default());
        let mut registry = EndpointRegistryBuilder::new();
        registry
            .register_factory(ObservedResponsesFactory(calls.clone()))
            .unwrap();
        let endpoint_runtime = PreparedRunnerGraphEndpointRuntimeFactory::new(
            registry.freeze(),
            Arc::new(vec![ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("responses").unwrap(),
                config: RawEndpointConfig {
                    urls: vec![format!("http://{address}")],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            }]),
            authored_accounting(),
            Arc::new(
                aiperf_engine::request::http_execution::HttpNativeExecution::new(Arc::new(
                    aiperf_engine::request::turn_execution::HttpExecutionFactory,
                )),
            ),
            None,
            GraphCaptureSwitches {
                raw_enabled: true,
                ..GraphCaptureSwitches::default()
            },
        )
        .unwrap()
        .prepare_worker(clock.clone(), 0, "responses-model")
        .unwrap();
        let mut pool = LayeredSegmentBuilder::new();
        // Retained message: spacing + bare wide numeric + real escaped
        // value; the dropped reasoning item carries the only 1e2.
        let retained = Bytes::from_static(
            br#"{ "role" : "user", "content" : "keep", "meta" : { "id" : 18446744073709551617, "note" : "t\u0061" } }"#,
        );
        let unsafe_wire = Bytes::from_static(
            br#"{"role":"assistant","type":"reasoning","content":"opaque","trace":1e2}"#,
        );
        let dynamic_wire_text = r#"{"role":"user","content":"from channel"}"#;
        let retained_handle = pool.intern_raw(retained.clone()).unwrap();
        let unsafe_handle = pool.intern_raw(unsafe_wire.clone()).unwrap();
        let mut programs = ProgramBuilder::new();
        let mut node = empty_node();
        node.streaming = false;
        node.max_tokens = Some(1);
        node.request = Some(LlmRequestSpec::raw_messages(None, None, None));
        let mut channels = Vec::<String>::new();
        let items: Vec<PromptItem> = if dynamic {
            channels.push("late".into());
            vec![
                PromptItem::Seg(pool.view(retained_handle).unwrap()),
                PromptItem::Seg(pool.view(unsafe_handle).unwrap()),
                PromptItem::Splice(SpliceKey(0)),
            ]
        } else {
            vec![
                PromptItem::Seg(pool.view(retained_handle).unwrap()),
                PromptItem::Seg(pool.view(unsafe_handle).unwrap()),
            ]
        };
        node.program = programs.node(None, &items, 0, 0, &pool).unwrap();
        let arena = programs.finish();
        let channel_names = Arc::new(channels);
        let plan = |node_id: &str| GraphTracePlan {
            graph: GraphRecord {
                nodes: BTreeMap::from([(node_id.into(), node.clone().into())]).into(),
                state: if dynamic {
                    BTreeMap::from([
                        ("out".into(), Default::default()),
                        ("late".into(), Default::default()),
                    ])
                    .into()
                } else {
                    BTreeMap::from([("out".into(), Default::default())]).into()
                },
                edges: vec![
                    serde_json::from_value(serde_json::json!({
                        "source":"START", "target":node_id
                    }))
                    .unwrap(),
                ],
                programs: arena.clone(),
                program_channels: channel_names.clone(),
                ..GraphRecord::default()
            },
            trace: aiperf_core::model::graph::model::TraceRecord {
                id: "responses-http".into(),
                graph_ref: None,
                initial_state: if dynamic {
                    BTreeMap::from([(
                        "late".into(),
                        serde_json::json!([
                            {"role":"user","content":"from channel"}
                        ]),
                    )])
                } else {
                    BTreeMap::new()
                },
            },
            arrival_offset_ns: None,
        };
        let mut program = empty_recorded_program("responses-http");
        program.warmup = Some(plan("warmup"));
        program.profiling = plan("profile");
        let store: Arc<dyn SegmentStore> = Arc::new(pool.freeze().unwrap());
        let mut parts = worker_parts(
            clock.clone(),
            endpoint_runtime,
            store,
            123,
            Arc::new(DiscardGraphExecutionEvents),
        );
        parts.trace_driver = driver;
        parts.raw_enabled = true;
        let (sender, mut events) = mpsc::unbounded_channel();
        parts.events = channel_event_sink_for_probe(sender);
        let backend = GraphWorkerProbe::new(parts);
        let outcome = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            tokio::task::LocalSet::new().run_until(backend.execute_test_trace(program, None)),
        )
        .await
        .expect("responses native HTTP completes");
        if let Err(error) = &outcome {
            // Test-only diagnostics for parent reruns: drain the record
            // events FIRST — each terminal request's typed error detail,
            // response text and captured raw exchange — then the counters.
            let mut evidence = Vec::new();
            while let Ok(event) = events.try_recv() {
                if let GraphExecutionEvent::Record { record, .. } = event {
                    let raw_summary = record.raw.as_ref().map(|raw| {
                        let payload = String::from_utf8_lossy(&raw.request_payload);
                        let payload: &str = payload.get(..512).unwrap_or(&payload);
                        format!(
                            "status={:?} error={:?} request_payload(<=512)={payload:?} \
                             responses={:?}",
                            raw.record.status, raw.record.error, raw.record.responses,
                        )
                    });
                    evidence.push(format!(
                        "errored={} error_details={:?} response_text={:?} raw={:?}",
                        record.ingest.errored,
                        record.ingest.error_details,
                        record.output.response_text,
                        raw_summary,
                    ));
                }
            }
            let bodies = captured.lock().unwrap();
            panic!(
                "responses dispatch failed (dynamic={dynamic}): {error:?}; \
                 bodies captured: {}; compiled: {}; fallback_formatted: {}; \
                 records: {:?}",
                bodies.len(),
                calls.compiled.load(Ordering::SeqCst),
                calls.fallback_formatted.load(Ordering::SeqCst),
                evidence,
            );
        }
        let bodies = captured.lock().unwrap();
        assert_eq!(bodies.len(), 2, "one warmup then one profiling request");
        let want_retained = std::str::from_utf8(&retained).unwrap().to_owned();
        for body in bodies.iter() {
            let fields: BTreeMap<String, &serde_json::value::RawValue> =
                serde_json::from_slice(body).unwrap();
            let items: Vec<Box<serde_json::value::RawValue>> =
                serde_json::from_slice(fields["input"].get().as_bytes()).unwrap();
            let texts: Vec<&str> = items.iter().map(|item| item.get()).collect();
            let expected_len = if dynamic { 2 } else { 1 };
            assert_eq!(
                texts.len(),
                expected_len,
                "exact input membership: {texts:?}"
            );
            assert_eq!(texts[0], want_retained, "retained wire exact: {texts:?}");
            if dynamic {
                assert_eq!(
                    texts[1], dynamic_wire_text,
                    "dynamic channel message keeps its canonical wire: {texts:?}"
                );
            }
            assert!(
                !texts.iter().any(|text| text.contains("opaque")),
                "replay-unsafe reasoning item must be omitted: {texts:?}"
            );
        }
        // Route proof via the observing adapter's real counters:
        // the static arm compiles the body (and never falls back to the
        // formatter); the splice-fed arm cannot compile and must use the
        // fallback formatter for every phase's dispatch.
        if dynamic {
            assert!(
                calls.fallback_formatted.load(Ordering::SeqCst) >= 2,
                "dynamic arm must format through the fallback per phase"
            );
        } else {
            assert!(
                calls.compiled.load(Ordering::SeqCst) >= 1,
                "static arm must compile the body at cold preparation"
            );
            assert_eq!(
                calls.fallback_formatted.load(Ordering::SeqCst),
                0,
                "static arm must not fall back to the formatter"
            );
        }
        let mut records = Vec::new();
        while let Ok(event) = events.try_recv() {
            if let GraphExecutionEvent::Record { record, .. } = event {
                records.push(record);
            }
        }
        assert_eq!(records.len(), 1, "warmup emits no profiling record");
        server.abort();
    }
}
