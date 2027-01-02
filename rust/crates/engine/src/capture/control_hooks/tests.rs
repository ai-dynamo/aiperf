// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;
use aiperf_core::clock::SimClock;
use aiperf_core::endpoints::RawEndpointConfig;
use aiperf_core::registry::EndpointId;
use async_trait::async_trait;
use bytes::Bytes;
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use {
    crate::endpoint_control::EndpointControlHttpError,
    crate::endpoint_control::EndpointControlHttpProvider,
    crate::endpoint_control::EndpointControlResponse,
    crate::endpoint_control::EndpointControlTransportTimings,
};

#[derive(Clone, Debug, Eq, PartialEq)]
struct RecordedRequest {
    request_id: String,
    method: EndpointControlMethod,
    path: String,
    absolute_deadline_ns: i64,
}

/// One scripted endpoint-control reply; anything unscripted succeeds with 204.
#[derive(Clone, Copy, Debug)]
enum ScriptedOutcome {
    Status(u16),
    TransportFailure,
    Pending,
    Yield,
}

#[derive(Clone, Debug, Default)]
struct RecordingState {
    prepared_urls: Rc<RefCell<Vec<String>>>,
    /// Headers each prepared handle would place on every control request.
    prepared_headers: Rc<RefCell<Vec<aiperf_core::model::exchange::headers::HeaderList>>>,
    requests: Rc<RefCell<Vec<RecordedRequest>>>,
    request_bodies: Rc<RefCell<Vec<EndpointControlBody>>>,
    scripted_outcomes: Rc<RefCell<VecDeque<ScriptedOutcome>>>,
}

#[derive(Debug)]
struct RecordingProvider {
    state: RecordingState,
}

impl RecordingProvider {
    fn new() -> Self {
        Self {
            state: RecordingState::default(),
        }
    }

    /// Build a provider whose handle replays `outcomes`, then succeeds.
    fn with_outcomes(outcomes: &[ScriptedOutcome]) -> Self {
        let provider = Self::new();
        *provider.state.scripted_outcomes.borrow_mut() = outcomes.iter().copied().collect();
        provider
    }
}

impl EndpointControlHttpProvider for RecordingProvider {
    fn prepare(
        &self,
        profile: ValidatedEndpointControlProfile,
    ) -> std::result::Result<
        Rc<dyn EndpointControlHttp>,
        crate::endpoint_control::EndpointControlPrepareError,
    > {
        self.state
            .prepared_urls
            .borrow_mut()
            .push(profile.display_url().to_owned());
        self.state
            .prepared_headers
            .borrow_mut()
            .push(profile.request_headers().expose_for_transport().clone());
        Ok(Rc::new(RecordingHandle {
            state: self.state.clone(),
        }))
    }
}

#[derive(Debug)]
struct RecordingHandle {
    state: RecordingState,
}

#[async_trait(?Send)]
impl EndpointControlHttp for RecordingHandle {
    async fn execute(
        &self,
        request: EndpointControlRequest,
        absolute_deadline_ns: i64,
        cancellation: LocalCancellationSignal,
    ) -> std::result::Result<EndpointControlResponse, EndpointControlHttpError> {
        self.state
            .request_bodies
            .borrow_mut()
            .push(request.body.clone());
        self.state.requests.borrow_mut().push(RecordedRequest {
            request_id: request.request_id,
            method: request.method,
            path: request.path,
            absolute_deadline_ns,
        });
        let scripted = self.state.scripted_outcomes.borrow_mut().pop_front();
        match scripted {
            Some(ScriptedOutcome::TransportFailure) => Err(EndpointControlHttpError {
                kind: EndpointControlHttpErrorKind::Transport,
                message: "connection refused".to_owned(),
                timings: None,
            }),
            Some(ScriptedOutcome::Pending) => {
                let revision = cancellation.revision();
                cancellation.changed(revision).await;
                Err(EndpointControlHttpError {
                    kind: EndpointControlHttpErrorKind::Transport,
                    message: "request cancelled".to_owned(),
                    timings: None,
                })
            }
            other => {
                if matches!(other, Some(ScriptedOutcome::Yield)) {
                    tokio::task::yield_now().await;
                }
                Ok(EndpointControlResponse {
                    status: match other {
                        Some(ScriptedOutcome::Status(status)) => status,
                        _ => 204,
                    },
                    headers: BTreeMap::new(),
                    encoded_body: Bytes::new(),
                    timings: EndpointControlTransportTimings::default(),
                })
            }
        }
    }
}

fn client() -> ClientConfig {
    ClientConfig {
        total_timeout_ns: Some(9_000_000_000),
        max_connections_per_origin: 8,
        ..ClientConfig::default()
    }
}

fn validated_profile_with_paths(base_url: &str) -> ValidatedEndpointProfileV2 {
    ValidatedEndpointProfileV2 {
        profile_id: "default".to_owned(),
        endpoint_id: EndpointId::new("chat").unwrap(),
        config: RawEndpointConfig {
            urls: vec![base_url.to_owned()],
            reset_kv_cache: Some(ResetKvCacheConfig {
                timeout_seconds: None,
                path: Some("/reset_prefix_cache".to_owned()),
                max_retry_seconds: None,
            }),
            server_profiler: Some(ServerProfilerConfig {
                urls: None,
                start_body: None,
                timeout_seconds: None,
                start_path: Some("/start_profile".to_owned()),
                stop_path: Some("/stop_profile".to_owned()),
            }),
            ..RawEndpointConfig::default()
        },
        client: client(),
        connection_reuse: aiperf_core::model::exchange::measure::ConnectionReuseStrategy::default(),
        session_header: None,
    }
}

#[test]
fn control_hook_profiles_do_not_inherit_the_benchmark_read_idle_deadline() {
    // Control hooks are not benchmark traffic. The endpoint-profile validator
    // gives benchmark traffic a non-zero read-idle bound, and a hook that
    // reuses the benchmark profile's client must not inherit it: its own
    // timeout policy governs.
    let mut benchmark = client();
    benchmark.read_idle_timeout_ns = Some(300_000_000_000);
    benchmark.head_idle_timeout_ns = Some(300_000_000_000);
    let profile = endpoint_control_profile(
        "http://127.0.0.1:8000/",
        &benchmark,
        &crate::endpoint_control::ResolvedRequestHeaders::default(),
        None,
    )
    .expect("control profile");
    assert_eq!(profile.client().read_idle_timeout_ns, None);
    assert_eq!(profile.client().head_idle_timeout_ns, None);
    assert_eq!(profile.client().max_connections_per_origin, 1);
    assert_eq!(profile.client().total_timeout_ns, Some(9_000_000_000));
}

#[test]
fn prepared_control_hooks_join_relative_paths_against_endpoint_origins() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let provider = RecordingProvider::new();
    let hooks = prepare_endpoint_control_hooks(
        clock,
        &provider,
        &validated_profile_with_paths(
            "http://127.0.0.1:8000/v1/chat/completions?trace=keep-me-out",
        ),
    )
    .expect("hooks prepare");

    assert_eq!(
        provider.state.prepared_urls.borrow().as_slice(),
        &["http://127.0.0.1:8000/"]
    );
    assert_eq!(
        hooks
            .reset_kv_cache
            .as_ref()
            .expect("reset hook")
            .display_path(),
        "/reset_prefix_cache"
    );
    assert_eq!(
        hooks
            .server_profiler
            .as_ref()
            .expect("profiler hook")
            .display_start_path(),
        "/start_profile"
    );
    assert_eq!(
        hooks
            .server_profiler
            .as_ref()
            .expect("profiler hook")
            .display_stop_path(),
        "/stop_profile"
    );
}

#[tokio::test]
async fn prepared_control_hook_runners_post_configured_paths() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let provider = RecordingProvider::new();
    let mut profile = validated_profile_with_paths("http://127.0.0.1:8000");
    profile.config.reset_kv_cache = Some(ResetKvCacheConfig {
        timeout_seconds: Some(5.0),
        path: Some("/reset_prefix_cache".to_owned()),
        max_retry_seconds: None,
    });
    profile.config.server_profiler = Some(ServerProfilerConfig {
        urls: None,
        start_body: None,
        timeout_seconds: Some(6.0),
        start_path: Some("/start_profile".to_owned()),
        stop_path: Some("/stop_profile".to_owned()),
    });
    let hooks = prepare_endpoint_control_hooks(clock, &provider, &profile).expect("hooks prepare");

    let reset = hooks.reset_kv_cache.as_ref().expect("reset hook");
    let reset_outcome = run_reset_kv_cache(reset).await.expect("reset executes");
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.expect("profiler hook"),
    ));
    profiler.acquire().await.expect("start executes");
    profiler.release().await.expect("stop executes");
    assert_eq!(reset_outcome.request_count, 1);

    assert_eq!(
        provider.state.requests.borrow().as_slice(),
        &[
            RecordedRequest {
                request_id: "control-hook-reset_kv_cache-0".to_owned(),
                method: EndpointControlMethod::Post,
                path: "/reset_prefix_cache".to_owned(),
                absolute_deadline_ns: 5_000_000_000,
            },
            RecordedRequest {
                request_id: "control-hook-server_profiler.start-0".to_owned(),
                method: EndpointControlMethod::Post,
                path: "/start_profile".to_owned(),
                absolute_deadline_ns: 6_000_000_000,
            },
            RecordedRequest {
                request_id: "control-hook-server_profiler.stop-0".to_owned(),
                method: EndpointControlMethod::Post,
                path: "/stop_profile".to_owned(),
                absolute_deadline_ns: 6_000_000_000,
            },
        ]
    );
}

#[tokio::test]
async fn separate_profiler_origins_receive_compact_json_without_moving_cache_reset() {
    let provider = RecordingProvider::new();
    let mut profile = validated_profile_with_paths("http://frontend.test:8000/v1");
    let start_body: serde_json::Map<String, serde_json::Value> = serde_json::from_str(
        r#"{"num_steps":20,"output_dir":"/tmp/capture","nested":{"keep":true}}"#,
    )
    .unwrap();
    profile.config.server_profiler = Some(ServerProfilerConfig {
        urls: Some(vec![
            "http://worker-one.test:9090/path".to_owned(),
            "http://worker-two.test:9090/other".to_owned(),
            "http://worker-one.test:9090/duplicate-origin".to_owned(),
        ]),
        start_body: Some(start_body),
        timeout_seconds: Some(6.0),
        start_path: Some("/engine/control/start_profile".to_owned()),
        stop_path: Some("/engine/control/stop_profile".to_owned()),
    });
    let hooks = prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile)
        .expect("separate profiler hooks prepare");
    assert_eq!(
        provider.state.prepared_urls.borrow().as_slice(),
        &[
            "http://frontend.test:8000/",
            "http://worker-one.test:9090/",
            "http://worker-two.test:9090/",
        ]
    );

    run_reset_kv_cache(hooks.reset_kv_cache.as_ref().unwrap())
        .await
        .unwrap();
    let profiler = hooks.server_profiler.as_ref().unwrap();
    let started_origins = RefCell::new(Vec::new());
    let cancellation = LocalCancellationSignal::new();
    start_owned_server_profiler(profiler, &started_origins, &cancellation)
        .await
        .unwrap();
    stop_owned_server_profiler(profiler, &started_origins, &cancellation)
        .await
        .unwrap();

    let requests = provider.state.requests.borrow();
    let paths: Vec<&str> = requests
        .iter()
        .map(|request| request.path.as_str())
        .collect();
    assert_eq!(
        paths,
        [
            "/reset_prefix_cache",
            "/engine/control/start_profile",
            "/engine/control/start_profile",
            "/engine/control/stop_profile",
            "/engine/control/stop_profile",
        ]
    );
    let json = EndpointControlBody::Json(Bytes::from_static(
        br#"{"num_steps":20,"output_dir":"/tmp/capture","nested":{"keep":true}}"#,
    ));
    assert_eq!(
        provider.state.request_bodies.borrow().as_slice(),
        &[
            EndpointControlBody::Empty,
            json.clone(),
            json,
            EndpointControlBody::Empty,
            EndpointControlBody::Empty,
        ]
    );
}

#[test]
fn profiler_userinfo_is_rejected_without_echoing_credentials() {
    let mut profile = validated_profile_with_paths("http://frontend.test:8000/v1");
    profile.config.server_profiler = Some(ServerProfilerConfig {
        urls: Some(vec!["http://user:secret@worker.test:9090".to_owned()]),
        ..ServerProfilerConfig::default()
    });
    let error = prepare_endpoint_control_hooks(
        Rc::new(SimClock::new()),
        &RecordingProvider::new(),
        &profile,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("authentication headers"), "{error}");
    assert!(!error.contains("secret"), "{error}");
}

#[tokio::test]
async fn parity_control_hooks_post_once_per_unique_origin_in_authored_order() {
    let provider = RecordingProvider::new();
    let mut profile = validated_profile_with_paths("http://first.test:8000/v1");
    profile.config.urls.extend([
        "http://second.test:8000/v1".to_owned(),
        "http://first.test:8000/v2?tenant=blue#fragment".to_owned(),
    ]);
    let hooks =
        prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile).unwrap();
    assert_eq!(
        provider.state.prepared_urls.borrow().as_slice(),
        &["http://first.test:8000/", "http://second.test:8000/"]
    );
    let reset = hooks.reset_kv_cache.as_ref().unwrap();
    assert_eq!(run_reset_kv_cache(reset).await.unwrap().request_count, 2);
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.unwrap(),
    ));
    profiler.acquire().await.unwrap();
    profiler.release().await.unwrap();
    assert_eq!(provider.state.requests.borrow().len(), 6);
}

#[tokio::test]
async fn parity_control_hooks_derive_basic_auth_per_url_and_redact_failures() {
    let provider = RecordingProvider::with_outcomes(&[ScriptedOutcome::Status(401)]);
    let mut profile = validated_profile_with_paths(
        "http://user:password-sentinel@first.test:8000/v1?key=query-sentinel",
    );
    profile.config.urls.extend([
        "http://other:different@first.test:8000/v1".to_owned(),
        "http://first.test:8000/v1".to_owned(),
        "http://:@first.test:8000/v1".to_owned(),
    ]);
    let hooks = prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile)
        .expect("URL credentials must be accepted");
    {
        let prepared = provider.state.prepared_headers.borrow();
        for (headers, expected) in prepared.iter().zip([
            Some("Basic dXNlcjpwYXNzd29yZC1zZW50aW5lbA=="),
            Some("Basic b3RoZXI6ZGlmZmVyZW50"),
            None,
            Some("Basic Og=="),
        ]) {
            assert_eq!(headers.get("Authorization").map(String::as_str), expected);
        }
        assert_eq!(prepared.len(), 4);
    }
    assert_eq!(
        provider.state.prepared_urls.borrow()[0],
        "http://first.test:8000/"
    );
    let error = run_reset_kv_cache(hooks.reset_kv_cache.as_ref().unwrap())
        .await
        .unwrap_err();
    for diagnostic in [format!("{hooks:?}"), format!("{error:#}")] {
        assert!(!diagnostic.contains("password-sentinel"));
        assert!(!diagnostic.contains("query-sentinel"));
    }
}

#[tokio::test]
async fn control_hook_failures_redact_exact_path_credentials_but_execute_raw_paths() {
    let provider = RecordingProvider::with_outcomes(&[ScriptedOutcome::Status(500)]);
    let mut profile = validated_profile_with_paths("http://first.test:8000/v1");
    profile.config.api_key = Some("path-key-secret".to_owned());
    profile.config.headers = aiperf_core::model::exchange::headers::HeaderList::from([(
        "X-Api-Key",
        "header-path-secret",
    )]);
    profile.config.reset_kv_cache = Some(ResetKvCacheConfig {
        timeout_seconds: Some(5.0),
        path: Some("/reset/path-key-secret/header-path-secret".to_owned()),
        max_retry_seconds: None,
    });
    let hooks = prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile)
        .expect("hooks prepare");
    let reset = hooks.reset_kv_cache.as_ref().unwrap();
    assert_eq!(reset.display_path(), "/reset/<redacted>/<redacted>");
    let error = run_reset_kv_cache(reset).await.unwrap_err();
    for diagnostic in [format!("{hooks:?}"), format!("{error:#}")] {
        assert!(!diagnostic.contains("path-key-secret"), "{diagnostic}");
        assert!(!diagnostic.contains("header-path-secret"), "{diagnostic}");
        assert!(
            diagnostic.contains("/reset/<redacted>/<redacted>"),
            "{diagnostic}"
        );
    }
    assert_eq!(
        provider.state.requests.borrow()[0].path,
        "/reset/path-key-secret/header-path-secret"
    );
}

#[tokio::test]
async fn profiler_failures_redact_bearer_and_private_provenance_but_execute_raw_paths() {
    use aiperf_core::model::exchange::headers::HeaderList;
    use aiperf_core::model::exchange::redact::SecretValues;

    for fail_start in [true, false] {
        let outcomes = if fail_start {
            vec![ScriptedOutcome::Status(500)]
        } else {
            vec![ScriptedOutcome::Status(204), ScriptedOutcome::Status(500)]
        };
        let provider = RecordingProvider::with_outcomes(&outcomes);
        let mut profile = validated_profile_with_paths("http://first.test:8000/v1");
        profile.config.reset_kv_cache = None;
        profile.config.headers = HeaderList::from([
            ("Authorization", "Bearer   bearer-path-secret"),
            ("X-Tenant", "tenant-path-secret"),
            ("X-Public", "visible"),
        ]);
        profile
            .config
            .sensitive_header_names
            .insert("x-tenant".to_owned());
        profile.config.restored_secret_values =
            SecretValues::new(["restored-path-secret".to_owned()]);
        let start_path =
            "/start/bearer-path-secret/tenant-path-secret/restored-path-secret/visible";
        let stop_path = "/stop/bearer-path-secret/tenant-path-secret/restored-path-secret/visible";
        profile.config.server_profiler = Some(ServerProfilerConfig {
            start_path: Some(start_path.to_owned()),
            stop_path: Some(stop_path.to_owned()),
            ..Default::default()
        });
        let serialized = serde_json::to_value(&profile.config).expect("serialize runtime config");
        assert!(serialized.get("api_key").is_none());
        assert!(serialized.get("headers").is_none());

        let hooks = prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile)
            .expect("profiler hooks prepare");
        let profiler = hooks.server_profiler.expect("profiler hook");
        assert_eq!(
            profiler.display_start_path(),
            "/start/<redacted>/<redacted>/<redacted>/visible"
        );
        assert_eq!(
            profiler.display_stop_path(),
            "/stop/<redacted>/<redacted>/<redacted>/visible"
        );
        let debug = format!("{profiler:?}");
        let coordinator = Rc::new(ServerProfilerCoordinator::new(profiler));
        let error = if fail_start {
            coordinator.acquire().await.expect_err("start fails")
        } else {
            coordinator.acquire().await.expect("start succeeds");
            coordinator.release().await.expect_err("stop fails")
        };
        for diagnostic in [debug, format!("{error:#}")] {
            for secret in [
                "bearer-path-secret",
                "tenant-path-secret",
                "restored-path-secret",
            ] {
                assert!(!diagnostic.contains(secret), "{diagnostic}");
            }
            assert!(diagnostic.contains("/<redacted>/<redacted>/<redacted>/visible"));
        }
        let requests = provider.state.requests.borrow();
        assert_eq!(requests[0].path, start_path);
        if !fail_start {
            assert_eq!(requests[1].path, stop_path);
        }
    }
}

#[test]
fn control_hooks_refuse_conflicting_url_credentials_without_disclosure() {
    for auth_kind in ["header", "api_key", "sigv4", "invalid_login"] {
        let provider = RecordingProvider::new();
        let mut profile =
            validated_profile_with_paths("http://user:password-sentinel@host.test:8000/v1");
        match auth_kind {
            "header" => {
                profile
                    .config
                    .headers
                    .insert("authorization".into(), "Bearer other".into());
            }
            "api_key" => profile.config.api_key = Some("other".into()),
            "sigv4" => {
                profile.config.auth_type = Some(EndpointAuthType::Sigv4);
                profile.config.aws_region = Some("us-west-2".into());
                profile.config.aws_service = Some("sagemaker".into());
            }
            _ => profile.config.urls[0] = "http://u%3Ax:password-sentinel@host.test:8000/v1".into(),
        }
        let error = prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile)
            .unwrap_err();
        let diagnostic = format!("{error:#}");
        assert!(!diagnostic.contains("password-sentinel"));
        if matches!(auth_kind, "header" | "api_key") {
            assert!(diagnostic.contains("Cannot combine AUTHORIZATION header"));
        }
        assert!(provider.state.prepared_urls.borrow().is_empty());
    }
}

#[tokio::test]
async fn parity_control_hooks_send_basic_auth_over_http_once_per_origin() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use {
        crate::endpoint_control::NativeEndpointControlHttpProvider,
        crate::endpoint_control::RejectingSecretProviderResolver,
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let provider = NativeEndpointControlHttpProvider::new(
        clock.clone(),
        std::sync::Arc::new(RejectingSecretProviderResolver),
    );
    let mut profile = validated_profile_with_paths(&format!("http://user:secret@{address}/v1"));
    profile
        .config
        .urls
        .push(format!("http://user:secret@{address}/v2"));
    let hooks = prepare_endpoint_control_hooks(clock, &provider, &profile).unwrap();
    let server = async {
        let mut requests = Vec::new();
        for _ in 0..3 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut bytes = Vec::new();
            let mut chunk = [0; 1024];
            while !bytes.windows(4).any(|part| part == b"\r\n\r\n") {
                let read = socket.read(&mut chunk).await.unwrap();
                assert_ne!(read, 0);
                bytes.extend_from_slice(&chunk[..read]);
                assert!(bytes.len() < 64 * 1024);
            }
            requests.push(String::from_utf8(bytes).unwrap());
            socket
                .write_all(
                    b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
        }
        requests
    };
    let client = async {
        run_reset_kv_cache(hooks.reset_kv_cache.as_ref().unwrap())
            .await
            .unwrap();
        let profiler = Rc::new(ServerProfilerCoordinator::new(
            hooks.server_profiler.unwrap(),
        ));
        profiler.acquire().await.unwrap();
        profiler.release().await.unwrap();
    };
    let (requests, ()) = tokio::task::LocalSet::new()
        .run_until(async { tokio::join!(server, client) })
        .await;
    for (request, path) in
        requests
            .iter()
            .zip(["/reset_prefix_cache", "/start_profile", "/stop_profile"])
    {
        assert!(request.starts_with(&format!("POST {path} HTTP/1.1\r\n")));
        assert!(
            request
                .to_ascii_lowercase()
                .contains("authorization: basic dxnlcjpzzwnyzxq=")
        );
        assert!(!request.contains("user:secret"));
    }
}

#[test]
fn parity_control_hook_parse_diagnostics_redact_url_credentials() {
    let error = endpoint_control_base_url(
        "http://user:password-sentinel@host.test:invalid/v1?key=query-sentinel",
    )
    .unwrap_err();
    let diagnostic = format!("{error:#}");
    assert!(!diagnostic.contains("password-sentinel"));
    assert!(!diagnostic.contains("query-sentinel"));
}

#[tokio::test]
async fn overlapping_profiler_owners_share_one_control_session() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let provider = RecordingProvider::new();
    let hooks = prepare_endpoint_control_hooks(
        clock,
        &provider,
        &validated_profile_with_paths("http://127.0.0.1:8000"),
    )
    .expect("hooks prepare");
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.expect("profiler hook"),
    ));

    profiler
        .acquire()
        .await
        .expect("first phase starts profiler");
    profiler
        .acquire()
        .await
        .expect("overlapping phase shares profiler");
    profiler
        .release()
        .await
        .expect("successor releases ownership");
    profiler
        .release()
        .await
        .expect("predecessor stops profiler after drain");

    assert_eq!(
        provider
            .state
            .requests
            .borrow()
            .iter()
            .map(|request| request.path.as_str())
            .collect::<Vec<_>>(),
        ["/start_profile", "/stop_profile"]
    );
}

#[tokio::test]
async fn partial_profiler_start_rolls_back_successful_prefix_exactly_once() {
    let provider = RecordingProvider::with_outcomes(&[
        ScriptedOutcome::Status(204),
        ScriptedOutcome::Status(500),
    ]);
    let mut profile = validated_profile_with_paths("http://first.test:8000/v1");
    profile
        .config
        .urls
        .push("http://second.test:8000/v1".to_owned());
    let hooks =
        prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile).unwrap();
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.expect("profiler hook"),
    ));

    let error = profiler.acquire().await.expect_err("second start fails");
    let diagnostic = format!("{error:#}");
    assert!(diagnostic.contains("second.test:8000"), "{diagnostic}");
    assert!(diagnostic.contains("returned HTTP 500"), "{diagnostic}");
    assert!(!profiler.has_owners());

    profiler.force_stop().await.expect("rollback is complete");
    profiler.force_stop().await.expect("repeat stop is a no-op");

    assert_eq!(
        provider
            .state
            .requests
            .borrow()
            .iter()
            .map(|request| (request.request_id.as_str(), request.path.as_str()))
            .collect::<Vec<_>>(),
        [
            ("control-hook-server_profiler.start-0", "/start_profile"),
            ("control-hook-server_profiler.start-1", "/start_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
        ]
    );
}

#[tokio::test]
async fn rollback_failure_preserves_start_error_and_remains_retryable() {
    let provider = RecordingProvider::with_outcomes(&[
        ScriptedOutcome::Status(204),
        ScriptedOutcome::Status(500),
        ScriptedOutcome::Status(503),
    ]);
    let mut profile = validated_profile_with_paths("http://first.test:8000/v1");
    profile
        .config
        .urls
        .push("http://second.test:8000/v1".to_owned());
    let hooks =
        prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile).unwrap();
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.expect("profiler hook"),
    ));

    let error = profiler.acquire().await.expect_err("second start fails");
    let diagnostic = format!("{error:#}");
    assert!(diagnostic.contains("server_profiler.start"), "{diagnostic}");
    assert!(diagnostic.contains("second.test:8000"), "{diagnostic}");
    assert!(diagnostic.contains("returned HTTP 500"), "{diagnostic}");
    assert!(
        !diagnostic.contains("server_profiler.stop"),
        "rollback failure must not replace the start error: {diagnostic}"
    );

    profiler.force_stop().await.expect("retry stop succeeds");
    profiler.force_stop().await.expect("repeat stop is a no-op");

    assert_eq!(
        provider
            .state
            .requests
            .borrow()
            .iter()
            .map(|request| (request.request_id.as_str(), request.path.as_str()))
            .collect::<Vec<_>>(),
        [
            ("control-hook-server_profiler.start-0", "/start_profile"),
            ("control-hook-server_profiler.start-1", "/start_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
        ]
    );
}

#[tokio::test]
async fn reacquisition_retries_failed_stop_before_starting_a_fresh_session() {
    let provider = RecordingProvider::with_outcomes(&[
        ScriptedOutcome::Status(204),
        ScriptedOutcome::Status(503),
    ]);
    let hooks = prepare_endpoint_control_hooks(
        Rc::new(SimClock::new()),
        &provider,
        &validated_profile_with_paths("http://first.test:8000/v1"),
    )
    .unwrap();
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.expect("profiler hook"),
    ));

    profiler.acquire().await.expect("first start succeeds");
    profiler.release().await.expect_err("first stop fails");
    assert!(!profiler.has_owners());
    assert!(profiler.needs_stop());

    profiler.acquire().await.expect("retry stop then restart");
    profiler.release().await.expect("fresh session stops");
    assert!(!profiler.needs_stop());

    assert_eq!(
        provider
            .state
            .requests
            .borrow()
            .iter()
            .map(|request| (request.request_id.as_str(), request.path.as_str()))
            .collect::<Vec<_>>(),
        [
            ("control-hook-server_profiler.start-0", "/start_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
            ("control-hook-server_profiler.start-0", "/start_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
        ]
    );
}

#[tokio::test]
async fn failed_stop_retry_does_not_fail_reacquisition_or_duplicate_start() {
    let provider = RecordingProvider::with_outcomes(&[
        ScriptedOutcome::Status(204),
        ScriptedOutcome::Status(503),
        ScriptedOutcome::Status(503),
    ]);
    let hooks = prepare_endpoint_control_hooks(
        Rc::new(SimClock::new()),
        &provider,
        &validated_profile_with_paths("http://first.test:8000/v1"),
    )
    .unwrap();
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.expect("profiler hook"),
    ));

    profiler.acquire().await.expect("first start succeeds");
    profiler.release().await.expect_err("first stop fails");
    profiler
        .acquire()
        .await
        .expect("stop retry remains warning-only");
    profiler.release().await.expect("retained origin stops");
    assert!(!profiler.needs_stop());

    assert_eq!(
        provider
            .state
            .requests
            .borrow()
            .iter()
            .map(|request| (request.request_id.as_str(), request.path.as_str()))
            .collect::<Vec<_>>(),
        [
            ("control-hook-server_profiler.start-0", "/start_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
        ]
    );
}

#[tokio::test]
async fn stop_attempts_every_origin_and_aggregates_failures() {
    let provider = RecordingProvider::with_outcomes(&[
        ScriptedOutcome::Status(204),
        ScriptedOutcome::Status(204),
        ScriptedOutcome::Status(500),
        ScriptedOutcome::Status(503),
    ]);
    let mut profile = validated_profile_with_paths("http://first.test:8000/v1");
    profile
        .config
        .urls
        .push("http://second.test:8000/v1".to_owned());
    let hooks =
        prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile).unwrap();
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.expect("profiler hook"),
    ));

    profiler.acquire().await.expect("both origins start");
    let error = profiler.release().await.expect_err("both stops fail");
    let diagnostic = format!("{error:#}");
    assert!(diagnostic.contains("2 origin(s)"), "{diagnostic}");
    assert!(diagnostic.contains("first.test:8000"), "{diagnostic}");
    assert!(diagnostic.contains("second.test:8000"), "{diagnostic}");
    assert!(profiler.needs_stop());

    profiler.force_stop().await.expect("both retries succeed");
    assert!(!profiler.needs_stop());
    assert_eq!(
        provider
            .state
            .requests
            .borrow()
            .iter()
            .map(|request| (request.request_id.as_str(), request.path.as_str()))
            .collect::<Vec<_>>(),
        [
            ("control-hook-server_profiler.start-0", "/start_profile"),
            ("control-hook-server_profiler.start-1", "/start_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
            ("control-hook-server_profiler.stop-1", "/stop_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
            ("control-hook-server_profiler.stop-1", "/stop_profile"),
        ]
    );
}

#[tokio::test]
async fn concurrent_release_and_acquire_serialize_stop_and_restart() {
    let provider =
        RecordingProvider::with_outcomes(&[ScriptedOutcome::Status(204), ScriptedOutcome::Yield]);
    let hooks = prepare_endpoint_control_hooks(
        Rc::new(SimClock::new()),
        &provider,
        &validated_profile_with_paths("http://first.test:8000/v1"),
    )
    .unwrap();
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.expect("profiler hook"),
    ));
    profiler.acquire().await.expect("initial start succeeds");

    tokio::task::LocalSet::new()
        .run_until(async {
            let release_profiler = profiler.clone();
            let release = tokio::task::spawn_local(async move { release_profiler.release().await });
            tokio::task::yield_now().await;
            assert!(!release.is_finished(), "first stop yields in flight");
            let acquire_profiler = profiler.clone();
            let acquisition =
                tokio::task::spawn_local(async move { acquire_profiler.acquire().await });
            let (release, acquisition) = tokio::join!(release, acquisition);
            release.expect("release task").expect("release succeeds");
            acquisition
                .expect("acquisition task")
                .expect("reacquisition succeeds");
        })
        .await;
    profiler.force_stop().await.expect("fresh session stops");

    assert_eq!(
        provider
            .state
            .requests
            .borrow()
            .iter()
            .map(|request| (request.request_id.as_str(), request.path.as_str()))
            .collect::<Vec<_>>(),
        [
            ("control-hook-server_profiler.start-0", "/start_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
            ("control-hook-server_profiler.start-0", "/start_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
        ]
    );
}

#[tokio::test]
async fn force_stop_cancels_pending_acquisition_and_stops_prefix() {
    let provider =
        RecordingProvider::with_outcomes(&[ScriptedOutcome::Status(204), ScriptedOutcome::Pending]);
    let mut profile = validated_profile_with_paths("http://first.test:8000/v1");
    profile
        .config
        .urls
        .push("http://second.test:8000/v1".to_owned());
    let hooks =
        prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile).unwrap();
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.expect("profiler hook"),
    ));

    tokio::task::LocalSet::new()
        .run_until(async {
            let acquire_profiler = profiler.clone();
            let acquisition =
                tokio::task::spawn_local(async move { acquire_profiler.acquire().await });
            tokio::task::yield_now().await;
            assert!(!acquisition.is_finished(), "second start is pending");
            let stop_profiler = profiler.clone();
            let forced_stop =
                tokio::task::spawn_local(async move { stop_profiler.force_stop().await });
            let (acquisition, forced_stop) = tokio::join!(acquisition, forced_stop);
            acquisition
                .expect("acquisition task")
                .expect_err("forced stop interrupts startup");
            forced_stop
                .expect("forced-stop task")
                .expect("prefix stops");
        })
        .await;
    assert!(!profiler.needs_stop());

    assert_eq!(
        provider
            .state
            .requests
            .borrow()
            .iter()
            .map(|request| (request.request_id.as_str(), request.path.as_str()))
            .collect::<Vec<_>>(),
        [
            ("control-hook-server_profiler.start-0", "/start_profile"),
            ("control-hook-server_profiler.start-1", "/start_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
        ]
    );
}

#[tokio::test]
async fn cancelled_profiler_start_retains_successful_prefix_for_forced_stop_retry() {
    let provider = RecordingProvider::with_outcomes(&[
        ScriptedOutcome::Status(204),
        ScriptedOutcome::Pending,
        ScriptedOutcome::Status(503),
    ]);
    let mut profile = validated_profile_with_paths("http://first.test:8000/v1");
    profile
        .config
        .urls
        .push("http://second.test:8000/v1".to_owned());
    let hooks =
        prepare_endpoint_control_hooks(Rc::new(SimClock::new()), &provider, &profile).unwrap();
    let profiler = Rc::new(ServerProfilerCoordinator::new(
        hooks.server_profiler.expect("profiler hook"),
    ));

    tokio::task::LocalSet::new()
        .run_until(async {
            let task_profiler = profiler.clone();
            let acquisition =
                tokio::task::spawn_local(async move { task_profiler.acquire().await });
            tokio::task::yield_now().await;
            assert!(!acquisition.is_finished(), "second start is pending");
            acquisition.abort();
            assert!(acquisition.await.unwrap_err().is_cancelled());

            profiler.force_stop().await.expect_err("first stop fails");
            assert!(profiler.needs_stop());
            profiler.force_stop().await.expect("retry stops prefix");
            profiler.force_stop().await.expect("repeat stop is a no-op");
        })
        .await;

    assert_eq!(
        provider
            .state
            .requests
            .borrow()
            .iter()
            .map(|request| (request.request_id.as_str(), request.path.as_str()))
            .collect::<Vec<_>>(),
        [
            ("control-hook-server_profiler.start-0", "/start_profile"),
            ("control-hook-server_profiler.start-1", "/start_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
            ("control-hook-server_profiler.stop-0", "/stop_profile"),
        ]
    );
}

#[test]
fn profile_value_helper_prepares_hooks_from_authored_endpoint_shape() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let provider = RecordingProvider::new();
    let hooks = prepare_endpoint_control_hooks_from_profile_value(
        clock,
        &provider,
        &serde_json::json!({
            "type": "chat",
            "urls": ["http://127.0.0.1:8000/v1/chat/completions"],
            "timeout_seconds": 30.0,
            "ssl_verify": true,
            "http2": false,
            "connection_limit": 4,
            "keepalive_timeout": 15.0,
            "reset_kv_cache": {
                "path": "/reset_prefix_cache"
            },
            "server_profiler": {
                "start_path": "/start_profile",
                "stop_path": "/stop_profile"
            }
        }),
    )
    .expect("hooks prepare from value");

    assert!(hooks.reset_kv_cache.is_some());
    assert!(hooks.server_profiler.is_some());
    assert_eq!(
        provider.state.prepared_urls.borrow().as_slice(),
        &["http://127.0.0.1:8000/"]
    );
}

/// Prepare hooks for one endpoint dialect, key, and authored header set, and
/// return the headers every control POST would carry.
fn prepared_control_headers(
    endpoint_id: &str,
    api_key: Option<&str>,
    headers: &[(&str, &str)],
) -> aiperf_core::model::exchange::headers::HeaderList {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let provider = RecordingProvider::new();
    let mut profile = validated_profile_with_paths("http://127.0.0.1:8000");
    profile.endpoint_id = EndpointId::new(endpoint_id).expect("endpoint id");
    profile.config.api_key = api_key.map(str::to_owned);
    profile.config.headers = headers
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect();
    prepare_endpoint_control_hooks(clock, &provider, &profile).expect("hooks prepare");
    let prepared = provider.state.prepared_headers.borrow();
    assert_eq!(prepared.len(), 1, "one endpoint URL prepares one handle");
    prepared[0].clone()
}

#[test]
fn control_posts_carry_bearer_auth_from_the_endpoint_api_key() {
    let headers = prepared_control_headers("chat", Some("sk-control-hook"), &[]);

    assert_eq!(
        headers.get("Authorization").map(String::as_str),
        Some("Bearer sk-control-hook")
    );
}

#[test]
fn explicit_sigv4_suppresses_api_key_auth_on_control_posts() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let provider = RecordingProvider::new();
    let mut profile = validated_profile_with_paths("http://127.0.0.1:8000");
    profile.endpoint_id = EndpointId::new("chat").expect("endpoint id");
    profile.config.api_key = Some("sk-suppressed".to_owned());
    profile.config.auth_type = Some(EndpointAuthType::Sigv4);
    profile.config.aws_region = Some("us-west-2".to_owned());
    profile.config.aws_service = Some("sagemaker".to_owned());
    prepare_endpoint_control_hooks(clock, &provider, &profile).expect("hooks prepare");

    let prepared = provider.state.prepared_headers.borrow();
    assert_eq!(prepared.len(), 1, "one endpoint URL prepares one handle");
    assert!(
        !prepared[0].contains_key("Authorization"),
        "SigV4 signs Authorization itself; the API key must not preempt it: {:?}",
        prepared[0]
    );
}

#[test]
fn messages_control_posts_authenticate_with_x_api_key_and_a_version() {
    let headers = prepared_control_headers("messages", Some("sk-anthropic"), &[]);

    assert_eq!(
        headers.get("x-api-key").map(String::as_str),
        Some("sk-anthropic")
    );
    assert_eq!(
        headers.get("anthropic-version").map(String::as_str),
        Some("2023-06-01")
    );
    assert!(
        !headers.contains_key("Authorization"),
        "Anthropic Messages must not receive bearer auth: {headers:?}"
    );
}

#[test]
fn authored_headers_pass_through_and_the_api_key_overrides_a_preconfigured_key() {
    let headers = prepared_control_headers(
        "messages",
        Some("sk-authored"),
        &[
            ("x-api-key", "sk-stale-preconfigured"),
            ("x-gateway-route", "control-plane"),
        ],
    );

    assert_eq!(
        headers.get("x-api-key").map(String::as_str),
        Some("sk-authored"),
        "--api-key must win over a preconfigured x-api-key header"
    );
    assert_eq!(
        headers.get("x-gateway-route").map(String::as_str),
        Some("control-plane")
    );
}

#[test]
fn control_posts_without_a_credential_send_no_authorization_header() {
    let headers = prepared_control_headers("chat", None, &[]);

    assert!(
        headers.is_empty(),
        "a credential-free endpoint must add no endpoint-control headers: {headers:?}"
    );
}

#[test]
fn profile_value_path_carries_the_authored_key_and_headers() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let provider = RecordingProvider::new();
    prepare_endpoint_control_hooks_from_profile_value(
        clock,
        &provider,
        &serde_json::json!({
            "type": "chat",
            "urls": ["http://127.0.0.1:8000/v1/chat/completions"],
            "timeout_seconds": 30.0,
            "ssl_verify": true,
            "connection_limit": 4,
            "keepalive_timeout": 15.0,
            "api_key": "sk-from-json",
            "headers": {"x-gateway-route": "control-plane"},
            "reset_kv_cache": {},
        }),
    )
    .expect("hooks prepare from value");

    let prepared = provider.state.prepared_headers.borrow();
    assert_eq!(
        prepared[0].get("Authorization").map(String::as_str),
        Some("Bearer sk-from-json")
    );
    assert_eq!(
        prepared[0].get("x-gateway-route").map(String::as_str),
        Some("control-plane")
    );
}

/// One authored endpoint-profile object with `overrides` merged over the
/// minimal shape the hook path requires.
fn control_profile_value(overrides: serde_json::Value) -> serde_json::Value {
    let mut base = serde_json::json!({
        "type": "chat",
        "urls": ["http://127.0.0.1:8000/v1/chat/completions"],
        "timeout_seconds": 30.0,
        "ssl_verify": true,
        "http2": false,
        "connection_limit": 4,
        "keepalive_timeout": 15.0,
        "reset_kv_cache": {},
    });
    if let (Some(base_map), Some(overrides_map)) = (base.as_object_mut(), overrides.as_object()) {
        for (key, value) in overrides_map {
            base_map.insert(key.clone(), value.clone());
        }
    }
    base
}

/// An authored `endpoint.uds_path` must reach the control client the reset
/// hook dials with, instead of being silently dropped so the POST goes out
/// over TCP to the URL host. Both the single-process reset hook
/// (`cli/execute_mode.rs`) and the distributed controller build that client
/// through this decode, so the assertion is on the exact `ClientConfig`
/// those paths hand to the endpoint-control provider.
#[cfg(unix)]
#[test]
fn profile_value_carries_the_authored_uds_path_into_the_control_client() {
    let profile = validated_profile_from_value(&control_profile_value(serde_json::json!({
        "uds_path": "/tmp/aiperf-control.sock"
    })))
    .expect("profile decodes");

    assert_eq!(
        profile.client.uds_path.as_deref(),
        Some("/tmp/aiperf-control.sock"),
        "an authored uds_path must reach the control client, not be dropped to a TCP dial"
    );
}

/// A Unix-domain socket replaces the whole TCP/TLS/proxy dial path, so the
/// hook path refuses every authored policy its UDS dial would silently drop
/// rather than downgrading to a cleartext socket dial (mirroring
/// the refusals at the hook's HTTP-only dial surface).
#[cfg(unix)]
#[test]
fn profile_value_refuses_uds_path_that_would_drop_tls_or_a_proxy() {
    for (overrides, expected) in [
        (
            serde_json::json!({"urls": ["https://example.test"], "uds_path": "/tmp/aiperf.sock"}),
            "an authored https:// endpoint URL could not take effect",
        ),
        (
            serde_json::json!({
                "uds_path": "/tmp/aiperf.sock",
                "proxy": "http://proxy.invalid:8080"
            }),
            "proxy could not take effect",
        ),
        (
            serde_json::json!({
                "uds_path": "/tmp/aiperf.sock",
                "ssl_ca_bundle_path": "/nonexistent/ca.pem"
            }),
            "authored TLS material could not take effect",
        ),
        (
            serde_json::json!({"ssl_ca_bundle_path": "/nonexistent/ca.pem"}),
            "authored TLS material requires at least one https:// endpoint URL",
        ),
    ] {
        let error = prepare_endpoint_control_hooks_from_profile_value(
            Rc::new(SimClock::new()),
            &RecordingProvider::new(),
            &control_profile_value(overrides),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(expected), "{error}");
    }
}

/// Without a `uds_path` the hook keeps its TCP dial, so an authored proxy
/// and TLS material still reach the control client rather than being
/// dropped by the lossy re-decode.
#[test]
fn profile_value_carries_the_authored_proxy_into_the_control_client() {
    let profile = validated_profile_from_value(&control_profile_value(serde_json::json!({
        "proxy": "http://proxy.invalid:8080"
    })))
    .expect("profile decodes");

    assert!(
        profile.client.proxy.is_some(),
        "an authored proxy must reach the control client"
    );
}

/// The ambient decision is resolved per authored origin by the run
/// validator, and the hook path must repeat its homogeneity refusal: the
/// single proxy it resolves from `urls.first()` cannot represent a profile
/// whose origins disagree. Without the refusal a loopback-first profile
/// sends the reset POST to a foreign origin direct while the environment
/// says proxy, and the reversed order tunnels the loopback origin.
///
/// `ProxyConfig::from_env_for` reads the process environment, so the test
/// runs in a fresh child with `HTTP_PROXY` set and every other proxy
/// variable cleared, keeping the parent and its neighbors untouched.
#[test]
fn profile_value_refuses_a_proxy_from_env_profile_with_mixed_origin_decisions() {
    // `ran_in_child` returns true in the parent, which must bail out; the
    // fresh child runs the body with the proxy environment applied.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::profile_value_refuses_a_proxy_from_env_profile_with_mixed_origin_decisions"
        ),
        // Every removal must precede the one set: Windows environment names are
        // case-insensitive, so removing `http_proxy` after setting `HTTP_PROXY`
        // would delete the value this test depends on.
        &[
            ("http_proxy", None),
            ("HTTPS_PROXY", None),
            ("https_proxy", None),
            ("ALL_PROXY", None),
            ("all_proxy", None),
            ("NO_PROXY", None),
            ("no_proxy", None),
            ("HTTP_PROXY", Some("http://proxy.invalid:8080")),
        ],
    ) {
        return;
    }

    for urls in [
        // Loopback first: the resolved proxy is `None`, so the foreign
        // origin would be dialed direct.
        serde_json::json!(["http://127.0.0.1:8000", "http://models.internal"]),
        // Foreign first: the resolved proxy is set, so the loopback origin
        // would be tunnelled through it.
        serde_json::json!(["http://models.internal", "http://127.0.0.1:8000"]),
    ] {
        let error = validated_profile_from_value(&control_profile_value(serde_json::json!({
            "urls": urls,
            "proxy_from_env": true,
        })))
        .expect_err("a mixed-origin ambient profile must be refused")
        .to_string();
        assert!(
            error.contains("proxy_from_env requires identical proxy decisions"),
            "{error}"
        );
    }
}

/// An ambient proxy that applies to a *later* control-hook origin but cannot be
/// honoured must refuse the profile, exactly as the run validator does.
///
/// Every authored origin is resolved through the fallible resolver. An
/// infallible per-origin check collapses "a proxy applies but cannot be
/// spoken" into `None`, so a loopback-first (or `NO_PROXY`-first) profile
/// compares `None == None` and admits the foreign origin under a direct policy
/// while the operator's proxy — and any egress inspection it represents — is
/// silently bypassed.
///
/// `ProxyConfig::from_env_for` reads the process environment, so the test runs
/// in a fresh child with every uppercase and lowercase proxy variable
/// controlled.
#[test]
fn profile_value_refuses_an_unsupported_ambient_proxy_on_a_later_origin() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::profile_value_refuses_an_unsupported_ambient_proxy_on_a_later_origin"
        ),
        // Every removal must precede every set: Windows environment names are
        // case-insensitive, so removing `http_proxy`/`no_proxy` after setting
        // `HTTP_PROXY`/`NO_PROXY` would delete the value this test depends on.
        &[
            ("http_proxy", None),
            ("HTTPS_PROXY", None),
            ("https_proxy", None),
            ("ALL_PROXY", None),
            ("all_proxy", None),
            ("no_proxy", None),
            ("NO_PROXY", Some("localhost,excluded.example")),
            ("HTTP_PROXY", Some("https://proxy.example:3128")),
        ],
    ) {
        return;
    }

    for (name, urls) in [
        // Loopback first: the first origin resolves direct, the second is the
        // one the unsupported ambient proxy applies to.
        (
            "loopback-first",
            serde_json::json!(["http://localhost:8123", "http://external.example:8123"]),
        ),
        // `NO_PROXY`-first: same shape, excluded by name rather than by the
        // loopback rule.
        (
            "no-proxy-first",
            serde_json::json!([
                "http://excluded.example:8123",
                "http://external.example:8123"
            ]),
        ),
    ] {
        let error = validated_profile_from_value(&control_profile_value(serde_json::json!({
            "urls": urls,
            "proxy_from_env": true,
        })))
        .expect_err("an unhonourable ambient proxy must be refused, not bypassed")
        .to_string();
        assert!(
            error.contains("unsupported proxy scheme"),
            "{name}: {error}"
        );
        for leaked in ["proxy.example", "3128", "external.example", "localhost"] {
            assert!(
                !error.contains(leaked),
                "{name}: leaked {leaked:?}: {error}"
            );
        }
    }
}

/// The ambient decision carries the per-origin allowlist the transport
/// checks at dispatch, exactly as the run validator builds it, and only
/// under the ambient decision. A single authored origin is trivially
/// homogeneous, so this assertion needs no environment.
#[test]
fn profile_value_carries_the_ambient_proxy_origin_allowlist() {
    let ambient = validated_profile_from_value(&control_profile_value(serde_json::json!({
        "proxy_from_env": true
    })))
    .expect("profile decodes");
    assert_eq!(
        ambient
            .client
            .ambient_proxy_origins
            .as_ref()
            .map(|origins| origins.len()),
        Some(1),
        "the ambient decision must carry one prepared origin per authored URL"
    );

    for overrides in [
        serde_json::json!({"proxy_from_env": true, "proxy": "http://proxy.invalid:8080"}),
        serde_json::json!({"proxy": "http://proxy.invalid:8080"}),
        serde_json::json!({}),
    ] {
        let profile = validated_profile_from_value(&control_profile_value(overrides))
            .expect("profile decodes");
        assert!(
            profile.client.ambient_proxy_origins.is_none(),
            "the allowlist belongs to the ambient decision alone"
        );
    }
}

/// `ssl_verify=false` alongside authored TLS material is refused with a
/// diagnostic naming the contradiction, rather than failing later inside
/// `ValidatedEndpointControlProfile::new` with no mention of the material.
#[test]
fn profile_value_refuses_ssl_verify_false_with_authored_tls_material() {
    let error = prepare_endpoint_control_hooks_from_profile_value(
        Rc::new(SimClock::new()),
        &RecordingProvider::new(),
        &control_profile_value(serde_json::json!({
            "urls": ["https://example.test"],
            "ssl_ca_bundle_path": "/nonexistent/ca.pem",
            "ssl_verify": false,
        })),
    )
    .expect_err("ssl_verify=false with TLS material must be refused")
    .to_string();

    assert!(
        error.contains("ssl_verify=false contradicts authored TLS material"),
        "{error}"
    );
}

/// A proxy-resolution failure embeds the authored proxy URL, which may carry
/// userinfo; the hook diagnostic must redact it like every other URL it
/// reports.
#[test]
fn profile_value_redacts_authored_proxy_credentials_in_the_parse_diagnostic() {
    let error = validated_profile_from_value(&control_profile_value(serde_json::json!({
        "proxy": "http://user:password-sentinel@host.test:invalid"
    })))
    .expect_err("an unparseable proxy URL must be refused")
    .to_string();

    assert!(!error.contains("password-sentinel"), "{error}");
    assert!(error.contains("invalid proxy URL"), "{error}");
}

/// With no proxy in play the first URL is never a proxy target, so an
/// unparseable URL keeps the endpoint-URL diagnostic instead of being
/// mislabelled as one.
#[test]
fn profile_value_names_the_endpoint_url_when_no_proxy_is_in_play() {
    let error = prepare_endpoint_control_hooks_from_profile_value(
        Rc::new(SimClock::new()),
        &RecordingProvider::new(),
        &control_profile_value(serde_json::json!({
            "urls": ["http://user:password-sentinel@host.test:invalid/v1"]
        })),
    )
    .expect_err("an unparseable endpoint URL must be refused")
    .to_string();

    assert!(error.contains("parsing endpoint URL"), "{error}");
    assert!(!error.contains("password-sentinel"), "{error}");
}

#[test]
fn unset_control_hook_timeouts_use_the_control_default_not_endpoint_timeout() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let provider = RecordingProvider::new();
    let mut profile = validated_profile_with_paths("http://127.0.0.1:8000");
    // A six-hour inference timeout must not leak into a control POST.
    profile.client.total_timeout_ns = Some(21_600_000_000_000);
    let hooks = prepare_endpoint_control_hooks(clock, &provider, &profile).expect("hooks prepare");

    let reset = hooks.reset_kv_cache.expect("reset hook");
    assert_eq!(reset.timeout_ns, DEFAULT_CONTROL_HOOK_TIMEOUT_NS);
    assert_eq!(reset.max_retry_ns, DEFAULT_RESET_KV_CACHE_MAX_RETRY_NS);
    assert_eq!(
        hooks.server_profiler.expect("profiler hook").timeout_ns,
        DEFAULT_CONTROL_HOOK_TIMEOUT_NS
    );
}

/// Run one reset hook to completion against a scripted provider, returning
/// the outcome and the number of control requests the hook issued.
fn run_scripted_reset(outcomes: &[ScriptedOutcome]) -> (Result<ControlHookOutcome>, usize) {
    let sim_clock = Rc::new(SimClock::new());
    let provider = RecordingProvider::with_outcomes(outcomes);
    let hooks = prepare_endpoint_control_hooks(
        sim_clock.clone(),
        &provider,
        &validated_profile_with_paths("http://127.0.0.1:8000"),
    )
    .expect("hooks prepare");
    let reset = hooks.reset_kv_cache.expect("reset hook");

    let slot = Rc::new(RefCell::new(None));
    let outcome_slot = slot.clone();
    sim_clock.drive(Box::pin(async move {
        *outcome_slot.borrow_mut() = Some(run_reset_kv_cache(&reset).await);
    }));

    let outcome = slot.borrow_mut().take().expect("reset hook completes");
    let trials = provider.state.requests.borrow().len();
    (outcome, trials)
}

#[test]
fn transient_reset_status_retries_until_the_server_accepts() {
    let (outcome, trials) =
        run_scripted_reset(&[ScriptedOutcome::Status(503), ScriptedOutcome::Status(503)]);

    assert!(outcome.is_ok());
    assert_eq!(trials, 3);
}

#[test]
fn transport_failure_retries_until_the_server_answers() {
    let (outcome, trials) = run_scripted_reset(&[
        ScriptedOutcome::TransportFailure,
        ScriptedOutcome::TransportFailure,
    ]);

    assert!(outcome.is_ok());
    assert_eq!(trials, 3);
}

#[test]
fn rejected_reset_status_fails_without_retrying() {
    let (outcome, trials) = run_scripted_reset(&[ScriptedOutcome::Status(400)]);

    assert!(outcome.is_err());
    assert_eq!(trials, 1);
}
