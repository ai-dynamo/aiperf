// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native HTTP endpoint preparation and wire proof.

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::endpoints::{PreparedEndpoint, RawEndpointConfig};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::model::exchange::query::QueryParams;
use aiperf_core::transport_http_wire::{
    client::http_client::SynchronousSseMessageFilter, config::ClientConfig,
    transport::http_transport::HttpTransport,
};
use aiperf_engine::transports::endpoint_binding::{
    HttpEndpointRequest, MetadataHttpEndpointBinding, prepare_request,
};
use axum::{Router, http::Uri, response::IntoResponse, routing::post};
use bytes::Bytes;
use http::HeaderMap;
use serde_json::Value;

/// Prepare a builtin endpoint by its open ID for the prepared HTTP binding.
fn prepared(endpoint_name: &str) -> Box<dyn PreparedEndpoint> {
    aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new(endpoint_name).unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap()
}

fn endpoint_request(body: Bytes) -> HttpEndpointRequest {
    HttpEndpointRequest {
        body: body.into(),
        headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        parameters: QueryParams::new(),
        endpoint_path: None,
        streaming: false,
        correlation_id: None,
        request_id: Some("request-1".into()),
        is_final_turn: true,
        cancel_after_ns: None,
        url_index: None,
        reuse: ConnectionReuseStrategy::Pooled,
    }
}

#[tokio::test]
async fn bounded_dispatch_uses_prepared_url_and_headers_on_the_wire() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (captured_tx, mut captured_rx) = tokio::sync::mpsc::unbounded_channel();
            let app = Router::new().route(
                "/v1/chat/completions",
                post(move |uri: Uri, headers: HeaderMap| {
                    let captured_tx = captured_tx.clone();
                    async move {
                        let _ = captured_tx.send((uri, headers));
                        (
                            [("content-type", "text/event-stream")],
                            concat!(
                                "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\\n\\n",
                                "data: [DONE]\\n\\n",
                            ),
                        )
                            .into_response()
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            tokio::task::spawn_local(async move {
                axum::serve(listener, app).await.unwrap();
            });

            let base_urls = vec![format!("http://{address}")];
            let chat = prepared("chat");
            let binding =
                MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "m");
            let mut request =
                endpoint_request(Bytes::from_static(br#"{\"model\":\"m\",\"messages\":[]}"#));
            request.streaming = true;
            request
                .headers
                .insert("x-endpoint-sentinel".into(), "typed-header".into());
            request
                .parameters
                .insert("dynamic".into(), "query-value".into());
            let mut prepared = prepare_request(&binding, &mut request).await.unwrap();
            // The retained `Url` is the endpoint dispatch authority. A
            // bounded path rebuilding from this compatibility field
            // would reject it before reaching the server.
            prepared.request_config_for_probe().url = "not a URL".into();

            let clock = RealClock::new();
            let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
            let mut filter = SynchronousSseMessageFilter::new(|_: i64, _: &SseMessage| true);
            let mut record = RequestRecord::started(clock.now_ns());
            prepared
                .dispatch_with_sse_filter(&transport, clock, &mut filter, &mut record)
                .await;
            assert_eq!(record.status, Some(200));
            let (uri, headers) = captured_rx.recv().await.unwrap();
            assert_eq!(uri.query(), Some("dynamic=query-value"));
            assert_eq!(
                headers
                    .get("x-endpoint-sentinel")
                    .and_then(|value| value.to_str().ok()),
                Some("typed-header")
            );
            assert_eq!(
                headers
                    .get("x-request-id")
                    .and_then(|value| value.to_str().ok()),
                Some("request-1")
            );
        })
        .await;
}

#[tokio::test]
async fn url_derived_basic_credentials_redact_raw_echoes_without_changing_dispatch() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (captured_tx, mut captured_rx) = tokio::sync::mpsc::unbounded_channel();
            let app = Router::new().route(
                "/v1/chat/completions",
                post(move |headers: HeaderMap, body: Bytes| {
                    let captured_tx = captured_tx.clone();
                    async move {
                        let authorization = headers
                            .get("authorization")
                            .and_then(|value| value.to_str().ok())
                            .map(str::to_owned);
                        let echo = authorization.as_deref().unwrap_or("public-no-auth");
                        let credentials = echo.strip_prefix("Basic ").unwrap_or(echo);
                        let response = axum::Json(serde_json::json!({
                            "error": {
                                "message": format!("public-marker {echo} {credentials}"),
                                "marker": "public-marker"
                            }
                        }));
                        assert!(
                            captured_tx.send((authorization, body)).is_ok(),
                            "the private wire capture receiver must remain available"
                        );
                        (http::StatusCode::SERVICE_UNAVAILABLE, response)
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::task::spawn_local(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
                    RawEndpointConfig {
                        urls: vec![
                            format!("http://u:x@{address}"),
                            format!("http://v:y@{address}"),
                            format!("http://{address}"),
                        ],
                        restored_secret_values:
                            aiperf_core::model::exchange::redact::SecretValues::new([
                                "inherited-secret-canary".to_owned(),
                            ]),
                        ..RawEndpointConfig::default()
                    },
                )
                .unwrap();
            let binding = MetadataHttpEndpointBinding::from_prepared(endpoint.as_ref(), &[], "m");
            let clock = RealClock::new();
            let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
            let payload =
                Bytes::from_static(br#"{"model":"m","messages":[],"marker":"public-marker"}"#);
            for (index, expected) in [Some("Basic dTp4"), Some("Basic djp5"), None]
                .into_iter()
                .enumerate()
            {
                let mut request = endpoint_request(payload.clone());
                request.url_index = Some(index as u32);
                let prepared = prepare_request(&binding, &mut request).await.unwrap();
                let provenance = &prepared.request_config().secret_values;
                assert!(
                    provenance.contains_text("inherited-secret-canary"),
                    "preparation must retain the existing binding inventory"
                );
                for (selected, header) in ["Basic dTp4", "Basic djp5"].into_iter().enumerate() {
                    let credentials = header.strip_prefix("Basic ").unwrap();
                    assert!(
                        provenance.contains_text(header) == (selected == index),
                        "derived header provenance must belong only to the selected URL"
                    );
                    assert!(
                        provenance.contains_text(credentials) == (selected == index),
                        "bare Basic provenance must belong only to the selected URL"
                    );
                }
                assert!(
                    prepared
                        .request_config()
                        .headers
                        .get("Authorization")
                        .map(String::as_str)
                        == expected,
                    "preparation must preserve the selected URL's actual wire authorization"
                );
                let request_payload = prepared.canonical_body().clone();
                let mut record = RequestRecord::started(clock.now_ns());
                prepared
                    .dispatch(
                        &transport,
                        clock.clone(),
                        &binding,
                        &mut |_, _| true,
                        &mut record,
                    )
                    .await;
                assert_eq!(record.status, Some(503));
                assert!(record.error.is_some());
                let (authorization, body) = captured_rx.recv().await.unwrap();
                assert!(
                    authorization.as_deref() == expected,
                    "the provider must receive the exact selected authorization"
                );
                assert_eq!(body, payload);
                let [Response::Text(response)] = record.responses.as_slice() else {
                    panic!("native capture retains the non-2xx response body")
                };
                assert_eq!(response.body.as_ref(), response.text.as_bytes());
                let body: Value = serde_json::from_str(&response.text).unwrap();
                let echo = expected.unwrap_or("public-no-auth");
                let credentials = echo.strip_prefix("Basic ").unwrap_or(echo);
                assert_eq!(
                    body["error"]["message"],
                    format!("public-marker {echo} {credentials}")
                );
                let error = record.error.as_ref().unwrap();
                assert_eq!(
                    error.kind,
                    aiperf_core::model::exchange::measure::ErrorKind::Http
                );
                assert_eq!(error.code, Some(503));
                assert!(error.message.contains("public-marker"));
                if let Some(header) = expected {
                    assert!(
                        error
                            .message
                            .contains(aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE),
                        "the actual provider credential echo must be redacted at capture"
                    );
                    let credentials = header.strip_prefix("Basic ").unwrap();
                    assert!(!error.message.contains(header));
                    assert!(!error.message.contains(credentials));
                }
                let mut ingest = aiperf_core::model::metrics::RecordIngest::minimal(
                    record.start_ns,
                    record.end_ns.unwrap(),
                    aiperf_core::model::metrics::Phase::Warmup,
                );
                ingest.errored = true;
                ingest.error_details = record.error.clone();
                let captured = aiperf_core::model::metrics::captured::CapturedRecord {
                    uuid: uuid::Uuid::nil(),
                    x_correlation_id: "session".into(),
                    output: Default::default(),
                    raw: Some(aiperf_core::model::metrics::captured::CapturedHttpExchange {
                        request_payload,
                        record,
                    }),
                    ingest,
                };
                let mut bytes = Vec::new();
                aiperf_results::records::write_raw_record_jsonl_row(
                    &mut bytes,
                    &captured,
                    aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                    &aiperf_results::records::OutputsWallClock::Virtual,
                )
                .unwrap();
                let persisted = String::from_utf8(bytes).unwrap();
                for needle in ["Basic dTp4", "dTp4", "Basic djp5", "djp5"] {
                    assert!(
                        !persisted.contains(needle),
                        "raw export must remove full and bare derived Basic spellings"
                    );
                }
                let row: Value = serde_json::from_str(&persisted).unwrap();
                assert!(
                    row["status"] == 503,
                    "raw export must retain the HTTP status"
                );
                assert!(
                    row["metadata"]["benchmark_phase"] == "warmup",
                    "raw export must retain the warmup phase"
                );
                assert_eq!(row["responses"].as_array().unwrap().len(), 1);
                assert_eq!(row["responses"][0]["text"], row["error"]["message"]);
                let mut selected = Vec::new();
                aiperf_results::records::write_raw_record_jsonl_row(
                    &mut selected,
                    &captured,
                    aiperf_core::model::report::profile_contract::ProfileArtifactContract::AgentX1_0_12,
                    &aiperf_results::records::OutputsWallClock::Virtual,
                )
                .unwrap();
                let selected: Value = serde_json::from_slice(&selected).unwrap();
                assert!(selected["responses"].as_array().unwrap().is_empty());
                let mut selected_control = row.clone();
                selected_control["responses"] = serde_json::json!([]);
                assert_eq!(selected, selected_control);
                let response: Value =
                    serde_json::from_str(row["error"]["message"].as_str().unwrap()).unwrap();
                assert!(
                    response["error"]["marker"] == "public-marker",
                    "raw export must retain noncredential provider metadata"
                );
            }
            server.abort();
        })
        .await;
}

#[tokio::test]
async fn restored_secret_provenance_redacts_copies_but_keeps_wire_credentials() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            // Deterministic seeded canaries in the three provenance
            // classes independent restoration covers: a benign-named
            // header, a URL query component, and a body extra field.
            let header_canary = "tenant-header-canary-0001";
            let url_canary = "tenant-url-canary-0002";
            let body_canary = "tenant-body-canary-0003";
            let (captured_tx, mut captured_rx) = tokio::sync::mpsc::unbounded_channel();
            let app = Router::new().route(
                "/v1/chat/completions",
                post(move |uri: Uri, headers: HeaderMap, body: Bytes| {
                    let captured_tx = captured_tx.clone();
                    async move {
                        let _ = captured_tx.send((uri, headers, body));
                        (
                            [("content-type", "text/event-stream")],
                            concat!(
                                "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\\n\\n",
                                "data: [DONE]\\n\\n",
                            ),
                        )
                            .into_response()
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            tokio::task::spawn_local(async move {
                axum::serve(listener, app).await.unwrap();
            });

            let base_urls = vec![format!("http://{address}")];
            // Production shape: independently restored provenance lives on
            // the endpoint config (seeded by the coordinator's profile
            // merge), while the resolved secret VALUE rides the per-turn
            // request headers — execute/entrypoints.rs clones
            // `endpoint.headers()` into every materialized request before
            // dispatch, and `prepare_request` dispatches request headers.
            let mut config = RawEndpointConfig::default();
            config.merge_restored_secret_values(
                &aiperf_core::model::exchange::redact::SecretValues::new([
                    header_canary.to_string(),
                    url_canary.to_string(),
                    body_canary.to_string(),
                ]),
            );
            let chat = aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
                    config,
                )
                .unwrap();
            let binding =
                MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "m");
            let mut request = endpoint_request(Bytes::from(format!(
                "{{\"model\":\"m\",\"messages\":[],\"token_hint\":\"{body_canary}\"}}"
            )));
            request.streaming = true;
            request
                .headers
                .insert("x-tenant".into(), header_canary.into());
            request
                .parameters
                .insert("tenant".into(), url_canary.into());
            let prepared = prepare_request(&binding, &mut request).await.unwrap();

            // The failure/export provenance union carries every restored
            // exact value: this is what request errors and raw record
            // exports redact against.
            let provenance = &prepared.request_config().secret_values;
            assert!(provenance.contains_text(header_canary));
            assert!(provenance.contains_text(url_canary));
            assert!(provenance.contains_text(body_canary));
            // Copies redact: an error string, a recorded URL, and a raw
            // body capture each lose the canary.
            let error_copy = format!("request failed with x-tenant {header_canary}");
            assert!(!provenance.redact_text(&error_copy).contains(header_canary));
            let url_copy = format!("http://{address}/v1/chat/completions?tenant={url_canary}");
            assert!(!provenance.redact_text(&url_copy).contains(url_canary));
            let body_copy = prepared.wire_body_for_probe().clone().into_contiguous();
            let redacted_body = provenance.redact_bytes(&body_copy);
            assert!(!String::from_utf8_lossy(&redacted_body).contains(body_canary));
            assert!(String::from_utf8_lossy(&body_copy).contains(body_canary));

            // Actual HTTP execution keeps its credentials: the server
            // observes the real header value, query component, and body.
            let clock = RealClock::new();
            let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
            let mut filter = SynchronousSseMessageFilter::new(|_: i64, _: &SseMessage| true);
            let mut record = RequestRecord::started(clock.now_ns());
            prepared
                .dispatch_with_sse_filter(&transport, clock, &mut filter, &mut record)
                .await;
            assert_eq!(record.status, Some(200));
            let (uri, headers, body) = captured_rx.recv().await.unwrap();
            assert_eq!(uri.query(), Some(format!("tenant={url_canary}").as_str()));
            assert_eq!(
                headers
                    .get("x-tenant")
                    .and_then(|value| value.to_str().ok()),
                Some(header_canary)
            );
            assert!(String::from_utf8_lossy(&body).contains(body_canary));
        })
        .await;
}
