// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner-local unit controls.

use super::*;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::transport_http_wire::config::ClientConfig;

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

#[test]
fn endpoint_request_and_policy_debug_hide_derived_values() {
    let mut request = endpoint_request(Bytes::from_static(b"fake-canary"));
    request
        .headers
        .insert("X-Tenant".into(), "fake-canary".into());
    request
        .parameters
        .insert("benign".into(), "fake-canary".into());
    request.endpoint_path = Some("https://example.test/fake-canary".into());
    request.correlation_id = Some("fake-canary".into());
    request.request_id = Some("fake-canary".into());
    let debug = format!("{request:?}");
    assert!(!debug.contains("fake-canary"), "{debug}");
    assert!(debug.contains("body_bytes"), "{debug}");
    assert!(debug.contains("X-Tenant"), "{debug}");

    let policy = HttpEndpointPolicy {
        url: "https://example.test/fake-canary".into(),
        credential_origin_url: "https://example.test/fake-canary".into(),
        content_type: RequestContentType::ApplicationJson,
        polling: None,
    };
    let debug = format!("{policy:?}");
    assert!(!debug.contains("fake-canary"), "{debug}");
    assert!(debug.contains("<redacted>"), "{debug}");
}

#[test]
fn response_decoder_does_not_interpret_binary_json() {
    let response = Response::Binary(aiperf_core::model::exchange::measure::BinaryResponse {
        perf_ns: 11,
        content_type: Some("application/octet-stream".into()),
        raw_bytes: Bytes::from_static(b"{\"ok\":true}"),
    });
    let decoded = decode_response(&response).unwrap();
    assert!(decoded.json.is_none());
    assert!(decoded.raw.is_none());
}

#[test]
fn response_decoder_normalizes_text_and_sse() {
    let text = Response::Text(aiperf_core::model::exchange::measure::TextResponse {
        perf_ns: 11,
        content_type: Some("application/json".into()),
        text: "{\"ok\":true}".into(),
        body: Bytes::from_static(b"{\"ok\":true}"),
    });
    assert_eq!(decode_response(&text).unwrap().json.unwrap()["ok"], true);

    let sse = SseMessage::parse("data: {\"token\":\"x\"}", 12);
    assert_eq!(
        decode_sse_response(&sse).unwrap().json.unwrap()["token"],
        "x"
    );
}

/// `raw` is a fallback the template and audio parsers read only when `json`
/// is absent, so a frame that decoded retains no text copy.
#[test]
fn sse_decoder_retains_raw_text_only_without_a_decoded_body() {
    let decoded = decode_sse_response(&SseMessage::parse("data: {\"token\":\"x\"}", 12)).unwrap();
    assert!(decoded.json.is_some());
    assert!(decoded.raw.is_none(), "a decoded frame keeps no raw copy");

    let text = decode_sse_response(&SseMessage::parse("data: not json", 13)).unwrap();
    assert!(text.json.is_none());
    assert_eq!(text.raw.as_deref(), Some("not json"));

    let eventstream = decode_aws_eventstream_response(
        &aiperf_core::model::exchange::measure::AwsEventStreamMessage {
            perf_ns: 14,
            line: "{\"token\":\"y\"}".into(),
            raw_line: Bytes::new(),
        },
    )
    .unwrap();
    assert!(eventstream.json.is_some());
    assert!(eventstream.raw.is_none());
}

#[test]
fn seconds_validation_accepts_zero_and_rejects_non_finite_values() {
    assert_eq!(seconds_to_ns(0.0, "timeout").unwrap(), 0);
    assert!(seconds_to_ns(f64::NAN, "timeout").is_err());
    assert_eq!(seconds_to_ns(0.25, "timeout").unwrap(), 250_000_000);
}

#[test]
fn url_authorization_binds_each_requests_credentials_to_its_selected_url() {
    // With derivation bound per selected URL, divergent credentials across an
    // endpoint's URLs are not a confusion channel — each origin's requests
    // carry exactly its own credentials, and a credential-free URL's
    // requests carry none (the oracle's per-request strip_auth_from_url).
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
            RawEndpointConfig {
                urls: vec![
                    "http://u:p@a.example:8001/v1".to_string(),
                    "http://v:q@b.example:8002/v1".to_string(),
                    "http://c.example:8003/v1".to_string(),
                ],
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let binding =
        MetadataHttpEndpointBinding::from_prepared(endpoint.as_ref(), &[], "fixture-model");
    assert_eq!(
        binding
            .url_authorization(None, false, Some(0))
            .unwrap()
            .as_deref(),
        Some("Basic dTpw"),
        "index 0 derives from the first URL's own userinfo"
    );
    assert_eq!(
        binding
            .url_authorization(None, false, Some(1))
            .unwrap()
            .as_deref(),
        Some("Basic djpx"),
        "index 1 derives the SECOND URL's distinct credentials"
    );
    assert_eq!(
        binding.url_authorization(None, false, Some(2)).unwrap(),
        None,
        "the credential-free URL's requests carry no header"
    );
    // The default index (no selection) is index 0.
    assert_eq!(
        binding
            .url_authorization(None, false, None)
            .unwrap()
            .as_deref(),
        Some("Basic dTpw")
    );
    // An out-of-range selection derives nothing rather than guessing.
    assert_eq!(
        binding.url_authorization(None, false, Some(9)).unwrap(),
        None
    );

    // The absolute-URL override arm (public API): the override's own
    // userinfo derives the header — never the selected base's. With no
    // userinfo on the override, NO base credentials cross over: the origin
    // actually dialed and the credentials on the wire always match.
    assert_eq!(
        binding
            .url_authorization(
                Some("http://x:y@override.example:9000/v1/chat/completions"),
                false,
                Some(0)
            )
            .unwrap()
            .as_deref(),
        Some("Basic eDp5"),
        "an absolute override derives from its own userinfo"
    );
    assert_eq!(
        binding
            .url_authorization(
                Some("http://override.example:9000/v1/chat/completions"),
                false,
                Some(0)
            )
            .unwrap(),
        None,
        "a credential-free override carries none of the base URLs' credentials"
    );
}

#[test]
fn fallback_binding_resolves_translated_origins_ahead_of_authored_ws_urls() {
    // The WebSocket HTTP/SSE fallback shares the authored
    // endpoint's prepared table (whose `urls` are `ws(s)://`); the
    // fallback sink's translated `http(s)://` origins must win, or the
    // fallback POST mangles to host `ws` on port 80.
    let ws_endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("responses").unwrap(),
            RawEndpointConfig {
                urls: vec!["ws://127.0.0.1:9999/v1/responses".to_string()],
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let translated = vec!["http://127.0.0.1:9999/v1/responses".to_string()];

    // Without the opt-in the ordinary authored-first selection applies: the
    // authored ws:// URL wins and mangles through the http:// scheme
    // prepend.
    let authored = MetadataHttpEndpointBinding::from_prepared(
        ws_endpoint.as_ref(),
        &translated,
        "fixture-model",
    );
    let mangled = url::Url::parse(&authored.endpoint_url(None, true, None).unwrap()).unwrap();
    assert_eq!(mangled.host_str(), Some("ws"));

    // The fallback opt-in resolves the translated origin, path preserved.
    let fallback = MetadataHttpEndpointBinding::from_prepared(
        ws_endpoint.as_ref(),
        &translated,
        "fixture-model",
    )
    .with_prefer_default_base_urls(true);
    assert_eq!(
        fallback.endpoint_url(None, true, None).unwrap(),
        "http://127.0.0.1:9999/v1/responses"
    );

    // On the fallback seam: the translated default carries the
    // fully empty `:@` marker verbatim (the ws translation is textual),
    // so derivation over it still yields the oracle's `Basic Og==`.
    let marked_translated = vec!["http://:@127.0.0.1:9999/v1/responses".to_string()];
    let marked = MetadataHttpEndpointBinding::from_prepared(
        ws_endpoint.as_ref(),
        &marked_translated,
        "fixture-model",
    )
    .with_prefer_default_base_urls(true);
    assert_eq!(
        marked
            .url_authorization(None, false, None)
            .unwrap()
            .as_deref(),
        Some("Basic Og=="),
        "the translated default's `:@` marker still derives"
    );
}

#[test]
fn endpoint_path_join_collapses_v1_and_full_suffix_overlap() {
    let chat = prepared("chat");
    let v1_base = vec!["http://host/v1".to_string()];
    let binding =
        MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &v1_base, "fixture-model");
    assert_eq!(
        binding
            .endpoint_url(Some("/v1/embeddings"), false, None)
            .unwrap(),
        "http://host/v1/embeddings"
    );

    let full_base = vec!["http://host/v1/images/generations".to_string()];
    let binding =
        MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &full_base, "fixture-model");
    assert_eq!(
        binding
            .endpoint_url(Some("/v1/images/generations"), false, None)
            .unwrap(),
        "http://host/v1/images/generations"
    );
}

#[test]
fn inference_binding_uses_shared_final_url_normalization() {
    let chat = prepared("chat");
    for (base, path, expected) in [
        (
            "http://host/proxy/?tenant=blue",
            "/q8-custom",
            "http://host/proxy/q8-custom?tenant=blue",
        ),
        ("http://host", "/q8-custom/", "http://host/q8-custom"),
        (
            "http://host",
            "/models/{model_name}/chat",
            "http://host/models/fixture-model/chat",
        ),
    ] {
        let base_urls = vec![base.to_owned()];
        let binding =
            MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "fixture-model");
        assert_eq!(
            binding.endpoint_url(Some(path), false, None).unwrap(),
            expected
        );
    }
}

#[test]
fn endpoint_path_templates_expand_model_name_before_url_joining() {
    let chat = prepared("chat");
    let base_urls = vec!["http://host/v1".to_string()];
    let binding =
        MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "sklearn-iris");
    assert_eq!(
        binding
            .endpoint_url(Some("/v1/models/{model_name}:predict"), false, None)
            .unwrap(),
        "http://host/v1/models/sklearn-iris:predict"
    );
    assert_eq!(
        binding
            .endpoint_url(
                Some("http://other/v2/models/{model_name}/infer"),
                false,
                None,
            )
            .unwrap(),
        "http://other/v2/models/sklearn-iris/infer"
    );
}

#[tokio::test]
async fn failed_preparation_preserves_canonical_body_without_echoing_it() {
    let base_urls = vec!["http://host/v1".to_string()];
    let chat = prepared("chat");
    let binding =
        MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "fixture-model");
    let body = Bytes::from_static(br#"{"messages":[{"role":"user","content":"private-payload"}]}"#);
    let mut request = endpoint_request(body.clone());
    request.headers.insert("x-invalid".into(), "\n".into());
    let error = prepare_request(&binding, &mut request)
        .await
        .expect_err("invalid header");
    assert!(error.to_string().contains("invalid request header value"));
    assert!(!error.to_string().contains("private-payload"));
    let aiperf_core::model::exchange::transport::body_views::WireBody::Contiguous(preserved) =
        &request.body
    else {
        panic!("failed preparation must preserve its original contiguous body");
    };
    assert_eq!(preserved, &body);
    assert_eq!(preserved.as_ptr(), body.as_ptr());
}

#[tokio::test]
async fn prepared_json_keeps_pinned_views_until_canonical_bytes_are_requested() {
    use aiperf_core::model::exchange::transport::body_views::BodyChunks;
    use aiperf_core::model::exchange::transport::body_views::PinnedBody;
    use aiperf_core::model::exchange::transport::body_views::WireBody;
    struct Chunks(Vec<Bytes>);
    impl BodyChunks for Chunks {
        fn chunk_count(&self) -> usize {
            self.0.len()
        }
        fn chunk(&self, index: usize) -> &[u8] {
            &self.0[index]
        }
    }
    let base_urls = vec!["http://host/v1".to_string()];
    let chat = prepared("chat");
    let binding =
        MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "fixture-model");
    let body = Bytes::from_static(br#"{"model":"m","messages":[]}"#);
    let mut request = endpoint_request(Bytes::new());
    request.body = WireBody::Views(
        PinnedBody::new(std::sync::Arc::new(Chunks(vec![
            body.slice(..13),
            body.slice(13..),
        ])))
        .unwrap(),
    );
    let prepared = prepare_request(&binding, &mut request).await.unwrap();
    assert!(matches!(prepared.wire_body, WireBody::Views(_)));
    assert!(
        prepared.canonical_views.get().is_none(),
        "preparation must not flatten the wire"
    );
    let retained = prepared.retain_canonical_body();
    assert!(matches!(retained, WireBody::Views(_)));
    assert!(
        prepared.canonical_views.get().is_none(),
        "post-response retention must not flatten the wire"
    );
    assert_eq!(retained.into_contiguous(), body);
    assert_eq!(prepared.canonical_body(), &body);
    let first = prepared.canonical_body().as_ptr();
    assert_eq!(
        prepared.canonical_body().as_ptr(),
        first,
        "canonical accounting copies at most once"
    );
    assert!(
        matches!(prepared.wire_body, WireBody::Views(_)),
        "canonical export must not replace the pinned transport buffer"
    );
}

#[tokio::test]
async fn metadata_binding_preserves_json_and_lowers_multipart_at_http_boundary() {
    let base_urls = vec!["http://host/v1".to_string()];
    let chat = prepared("chat");
    let binding =
        MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "fixture-model");
    let body = Bytes::from_static(br#"{"model":"m","messages":[]}"#);
    let request = prepare_request(&binding, &mut endpoint_request(body.clone()))
        .await
        .unwrap();
    // A JSON endpoint keeps no second handle; the accessor still answers
    // with the same bytes.
    assert!(request.canonical_body.is_none());
    assert_eq!(request.canonical_body(), &body);
    assert_eq!(request.wire_body.clone().into_contiguous(), body);
    assert_eq!(
        request.request_config.url,
        "http://host/v1/chat/completions"
    );

    let image = prepared("image_edit");
    let binding =
        MetadataHttpEndpointBinding::from_prepared(image.as_ref(), &base_urls, "fixture-model");
    let body = Bytes::from_static(
            br#"{"prompt":"edit","image":{"b64_data":"aGVsbG8=","filename":"in.txt","content_type":"text/plain"}}"#,
        );
    let request = prepare_request(&binding, &mut endpoint_request(body.clone()))
        .await
        .unwrap();
    // Multipart lowering rewrote the wire body, so the pre-lowering JSON is
    // retained separately and the raw artifact still records it verbatim.
    assert_eq!(request.canonical_body.as_ref(), Some(&body));
    assert_eq!(request.canonical_body(), &body);
    assert_ne!(request.wire_body.clone().into_contiguous(), body);
    // The encoder's boundary-bearing type travels as the typed body
    // encoding; authored headers are untouched.
    assert!(matches!(
        &request.request_config.body_encoding,
        BodyEncoding::Multipart { content_type }
            if content_type.starts_with("multipart/form-data; boundary=")
    ));
    assert!(request.authored_headers.is_empty());
}

/// Prepare a builtin chat endpoint whose raw config carries the given
/// SageMaker routing section (the overlay-era carrier).
fn prepared_chat_with_routing(
    routing: aiperf_core::model::exchange::endpoint::SageMakerRouting,
    auth: Option<(EndpointAuthType, &str)>,
) -> Box<dyn PreparedEndpoint> {
    let raw = RawEndpointConfig {
        sagemaker: Some(routing),
        auth_type: auth.map(|(auth_type, _)| auth_type),
        aws_region: auth.map(|(_, region)| region.to_owned()),
        ..RawEndpointConfig::default()
    };
    aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
            raw,
        )
        .unwrap()
}

#[tokio::test]
async fn sagemaker_overlay_binding_signs_with_the_derived_service() {
    let base_urls = vec!["https://runtime.sagemaker.us-west-2.amazonaws.com".to_string()];
    let chat = prepared_chat_with_routing(
        aiperf_core::model::exchange::endpoint::SageMakerRouting {
            endpoint_name: Some("fixture-endpoint".to_owned()),
            ..Default::default()
        },
        Some((EndpointAuthType::Sigv4, "us-west-2")),
    );
    let binding =
        MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "fixture-model");
    let prepared = prepare_request(
        &binding,
        &mut endpoint_request(Bytes::from_static(br#"{"messages":[]}"#)),
    )
    .await
    .unwrap();

    // The endpoint type's path is never used: SageMaker routes on the
    // request body through the quoted endpoint name.
    assert_eq!(
        prepared.request_config().url,
        "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/fixture-endpoint/invocations"
    );
    // An authored aws_service stays optional: the sagemaker transport
    // derives the signing name (the `sagemaker-runtime` API signs as
    // `sagemaker`).
    assert_eq!(
        prepared.request_config().sigv4,
        Some(SigV4Request::explicit("us-west-2", "sagemaker", None).expect("valid signing scope"))
    );
}

#[tokio::test]
async fn sagemaker_overlay_binding_without_auth_type_stays_unsigned() {
    // The derivation fills auth_type = sigv4 at materialize, but the
    // binding maps only authored state: without it nothing signs. This
    // is also the mock-server shape (loopback base, no auth).
    let base_urls = vec!["http://127.0.0.1:8000".to_string()];
    let chat = prepared_chat_with_routing(
        aiperf_core::model::exchange::endpoint::SageMakerRouting {
            endpoint_name: Some("fixture-endpoint".to_owned()),
            ..Default::default()
        },
        None,
    );
    let binding =
        MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "fixture-model");
    let prepared = prepare_request(
        &binding,
        &mut endpoint_request(Bytes::from_static(br#"{"messages":[]}"#)),
    )
    .await
    .unwrap();

    assert_eq!(prepared.request_config().sigv4, None);
    assert_eq!(
        prepared.request_config().url,
        "http://127.0.0.1:8000/endpoints/fixture-endpoint/invocations"
    );
}

#[tokio::test]
async fn prepared_request_retains_parsed_url_with_query_parameters() {
    let base_urls = vec!["http://host/v1?existing=1".to_string()];
    let chat = prepared("chat");
    let binding =
        MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "fixture-model");
    let mut request = endpoint_request(Bytes::from_static(br#"{\"model\":\"m\",\"messages\":[]}"#));
    request.parameters.insert("dynamic".into(), "two".into());

    let prepared = prepare_request(&binding, &mut request).await.unwrap();
    assert_eq!(prepared.url().query(), Some("existing=1&dynamic=two"));
}

/// Several new parameters reach the URL in authored order, as the
/// oracle's `urlencode` over a Python `dict` sends them.
#[tokio::test]
async fn prepared_request_appends_new_query_parameters_in_authored_order() {
    let base_urls = vec!["http://host/v1".to_string()];
    let chat = prepared("chat");
    let binding =
        MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "fixture-model");
    let mut request = endpoint_request(Bytes::from_static(br#"{\"model\":\"m\",\"messages\":[]}"#));
    request.parameters = QueryParams::from([("z", "1"), ("a", "2")]);

    let prepared = prepare_request(&binding, &mut request).await.unwrap();
    assert_eq!(prepared.url().query(), Some("z=1&a=2"));
}

#[tokio::test]
async fn prepared_dispatch_preserves_and_merges_repeated_query_pairs_on_the_wire() {
    for (params, expected_route) in [
        (
            QueryParams::new(),
            "/v1/chat/completions?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw%2F",
        ),
        (
            QueryParams::from([("tag", "replacement")]),
            "/v1/chat/completions?mode=strict&prefix=%2Fraw%2F&tag=replacement",
        ),
        (
            QueryParams::from([("other", "value")]),
            "/v1/chat/completions?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw%2F&other=value",
        ),
    ] {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            let mut request = Vec::new();
            let mut chunk = [0; 1024];
            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let count = socket.read(&mut chunk).unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&chunk[..count]);
                assert!(request.len() < 64 * 1024);
            }
            let request = String::from_utf8(request).unwrap();
            let route = request.split_whitespace().nth(1).unwrap().to_owned();
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
            )
            .unwrap();
            route
        });
        let base_urls = vec![format!(
            "http://{address}/v1?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/#fragment"
        )];
        let chat = prepared("chat");
        let binding =
            MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "fixture-model");
        let mut request = endpoint_request(Bytes::from_static(br#"{"messages":[]}"#));
        request.parameters = params;
        let prepared = prepare_request(&binding, &mut request).await.unwrap();
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
        let mut record = RequestRecord::started(clock.now_ns());
        tokio::task::LocalSet::new()
            .run_until(prepared.dispatch(
                &transport,
                clock,
                &binding,
                &mut |_, _| true,
                &mut record,
            ))
            .await;
        let route = server.join().unwrap();
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        assert!(record.error.is_none(), "{:?}", record.error);
        assert_eq!(route, expected_route);
    }
}

#[tokio::test]
async fn benign_header_without_restored_provenance_is_not_recollected() {
    // With no restored provenance and no env-backed header names (the
    // strict runtime registry seeds an empty set), name-based recollection
    // must NOT find a benign-named secret.
    let canary = "tenant-header-canary-untracked-0004";
    let chat = prepared("chat");
    // An unroutable but parseable base URL: preparation must reach the
    // provenance assertion; no dispatch happens in this test.
    let base_urls = vec!["http://127.0.0.1:1".to_string()];
    let binding = MetadataHttpEndpointBinding::from_prepared(chat.as_ref(), &base_urls, "m");
    let mut request = endpoint_request(Bytes::from_static(br#"{\"model\":\"m\",\"messages\":[]}"#));
    request.headers.insert("x-tenant".into(), canary.into());
    let prepared = prepare_request(&binding, &mut request).await.unwrap();
    assert!(!prepared.request_config.secret_values.contains_text(canary));
}

/// Oracle-golden consumer for transport URL selection: the
/// fixture is captured from the oracle's `AioHttpTransport.get_url`
/// composed with `BaseTransport.build_url` by
/// the oracle's golden generator.
#[derive(serde::Deserialize)]
struct UrlGolden {
    url_cases: Vec<UrlCase>,
}

#[derive(serde::Deserialize)]
struct UrlCase {
    name: String,
    input: UrlInput,
    outcome: String,
}

#[derive(serde::Deserialize)]
struct UrlInput {
    base_urls: Vec<String>,
    custom_endpoint: Option<String>,
    streaming: bool,
    url_index: Option<u32>,
    endpoint_params: Option<serde_json::Map<String, serde_json::Value>>,
    endpoint_type: String,
}

#[test]
fn url_selection_matches_oracle_goldens() {
    let golden: UrlGolden = serde_json::from_str(include_str!(
        "../../../../core/tests/transport_http_wire/fixtures/url_selection_oracle_62510dc2b.json"
    ))
    .expect("golden parses");
    let expected_names: Vec<&str> = [
        "plain",
        "scheme_less_base",
        "uppercase_scheme_kept",
        "v1_overlap_deduped",
        "trailing_slash_base",
        "custom_endpoint_set",
        "custom_endpoint_empty_appends_nothing",
        "custom_endpoint_leading_slash_stripped",
        "streaming_path_selected",
        "base_query_fragment_preserved",
        "multi_url_index_selected",
        "endpoint_params_merged",
        "endpoint_params_override_base_query",
        "base_multi_value_query_first_wins",
        "blank_query_value_kept",
        "query_space_percent_encoding",
        "hf_generate_nonstreaming_path",
        "hf_generate_streaming_path_selected",
    ]
    .into_iter()
    .collect();
    let actual: Vec<&str> = golden
        .url_cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(actual, expected_names, "case inventory drifted");
    for case in &golden.url_cases {
        let context = || format!("url case `{}`", case.name);
        // The oracle's `is not None` check treats an empty custom endpoint
        // as "append nothing"; the native prepare rejects an empty path
        // fail-closed ("endpoint.path must start with a leading slash").
        if case.name == "custom_endpoint_empty_appends_nothing" {
            let error = aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &aiperf_core::registry::registry_id::RegistryId::new(&case.input.endpoint_type)
                        .unwrap(),
                    RawEndpointConfig {
                        path: case.input.custom_endpoint.clone(),
                        ..RawEndpointConfig::default()
                    },
                )
                .expect_err("an empty custom endpoint must fail closed");
            assert!(
                error
                    .to_string()
                    .contains("must start with a leading slash"),
                "{}: {error}",
                context()
            );
            continue;
        }
        let chat = aiperf_core::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &aiperf_core::registry::registry_id::RegistryId::new(&case.input.endpoint_type)
                    .unwrap(),
                RawEndpointConfig {
                    path: case.input.custom_endpoint.clone(),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let binding = MetadataHttpEndpointBinding::from_prepared(
            chat.as_ref(),
            &case.input.base_urls,
            "fixture-model",
        );
        let joined = binding
            .endpoint_url(None, case.input.streaming, case.input.url_index)
            .unwrap_or_else(|error| panic!("{}: {error}", context()));
        let params: aiperf_core::model::exchange::query::QueryParams = case
            .input
            .endpoint_params
            .clone()
            .unwrap_or_default()
            .into_iter()
            .map(|(key, value)| (key, value.as_str().expect("string query param").to_owned()))
            .collect();
        let final_url =
            aiperf_core::transport_http_wire::transport::url::build_url(&joined, "", &params)
                .unwrap_or_else(|error| panic!("{}: {error}", context()));
        // Ordered repeated-pair preservation replaces the pinned first-value
        // capture; the original fixture stays byte-exact.
        let expected = if case.name == "base_multi_value_query_first_wins" {
            "http://host/x/v1/chat/completions?k=1&k=2"
        } else {
            &case.outcome
        };
        assert_eq!(&final_url, expected, "{}", context());
    }
}

/// An absolute endpoint target replaces the base URL outright, so it must name
/// a scheme this transport can dial.
///
/// Without the check, the value reaches `build_url`'s `http://{base}` fallback
/// and an absolute `grpc://host/x` becomes the malformed — but still parseable,
/// hence silent — `http://grpc//host/x`. `validate_online_run` never sees this
/// value: it admits the endpoint profile's URLs, not a per-request target.
#[test]
fn an_absolute_endpoint_target_must_be_http_or_https() {
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
            RawEndpointConfig {
                urls: vec!["http://a.example:8001".to_string()],
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let binding =
        MetadataHttpEndpointBinding::from_prepared(endpoint.as_ref(), &[], "fixture-model");

    for target in [
        "grpc://gpu-host:50051/x",
        "grpcs://gpu-host:50051/x",
        "ws://gpu-host:8000/x",
        "wss://gpu-host:8000/x",
    ] {
        let error = binding
            .endpoint_url(Some(target), false, None)
            .expect_err("a non-http absolute target must be refused");
        assert!(
            error
                .to_string()
                .contains("must be an http:// or https:// URL"),
            "unexpected refusal for {target}: {error}"
        );
    }

    // The accepted shapes are unchanged: an absolute http(s) target replaces
    // the base, and a rooted path still joins onto it.
    assert_eq!(
        binding
            .endpoint_url(Some("https://other.example/v1/x"), false, None)
            .unwrap(),
        "https://other.example/v1/x"
    );
    assert_eq!(
        binding
            .endpoint_url(Some("/v1/chat/completions"), false, None)
            .unwrap(),
        "http://a.example:8001/v1/chat/completions"
    );
}
