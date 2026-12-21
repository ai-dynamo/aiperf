// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Axum router construction.

use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Request};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Router, middleware};

use crate::config::{MockServerConfig, WebSocketMode};
use crate::handlers;
use crate::observability;
pub use crate::state::AppState;
use crate::state::AppStateError;

pub fn build_router(state: Arc<AppState>) -> Router {
    let mut router = Router::new()
        .route("/", get(handlers::root_info))
        .route("/health", get(handlers::health))
        .route("/v1/models", get(handlers::list_models))
        // GET is the OpenAI model-info / KServe v1 readiness route; POST on the
        // same path is the KServe v1 `:predict` inference verb (the model name
        // and `:predict` suffix arrive as one path segment).
        .route(
            "/v1/models/{id}",
            get(handlers::get_model).post(handlers::kserve_v1_predict),
        )
        .route("/v2/models/{model}/infer", post(handlers::kserve_v2_infer))
        .route(
            "/v2/models/{model}/ready",
            get(handlers::kserve_v2_model_ready),
        )
        .route("/v2/health/ready", get(handlers::kserve_v2_health_ready))
        .route("/v1/chat/completions", post(handlers::chat_completions))
        .route("/v1/messages", post(handlers::messages))
        .route("/v1/completions", post(handlers::text_completions))
        .route("/v1/embeddings", post(handlers::embeddings))
        .route("/v1/chat/embeddings", post(handlers::chat_embeddings))
        .route("/inference/v1/generate", post(handlers::vllm_generate))
        .route("/sglang/generate", post(handlers::sglang_generate))
        .route("/api/generate", post(handlers::ollama_generate))
        .route("/api/chat", post(handlers::ollama_chat))
        .route("/api/embed", post(handlers::ollama_embed))
        .route("/api/embeddings", post(handlers::ollama_embeddings))
        .route(
            "/endpoints/{endpoint_name}/invocations",
            post(handlers::sagemaker_invoke),
        )
        .route(
            "/endpoints/{endpoint_name}/invocations-response-stream",
            post(handlers::sagemaker_invoke_stream),
        )
        // Beyond-oracle test tooling: a canned AWS eventstream stream (with
        // an exception-frame fault mode) for the wire-level reader coverage.
        .route("/mock/eventstream", post(handlers::mock_eventstream))
        // KServe OpenAI-compatible `/openai/v1/*` aliases: the runner's KServe
        // chat/completions/embeddings factories default to these paths. They
        // dispatch to the identical OpenAI handlers above.
        .route(
            "/openai/v1/chat/completions",
            post(handlers::chat_completions),
        )
        .route("/openai/v1/completions", post(handlers::text_completions))
        .route("/openai/v1/embeddings", post(handlers::embeddings))
        .route("/openai/v1/models", get(handlers::list_models))
        .route("/v1/ranking", post(handlers::nim_ranking))
        .route("/rerank", post(handlers::hf_tei_rerank))
        .route("/v2/rerank", post(handlers::cohere_rerank))
        .route("/generate", post(handlers::tgi_generate))
        .route("/generate_stream", post(handlers::tgi_generate_stream))
        .route("/v1/images/generations", post(handlers::image_generation))
        .route("/v1/images/edits", post(handlers::image_edit))
        .route("/v1/videos", post(handlers::video_generation_submit))
        .route("/v1/videos/{id}", get(handlers::video_generation_poll))
        .route(
            "/v1/videos/{id}/content",
            get(handlers::video_generation_content),
        )
        .route(
            "/v1/audio/transcriptions",
            post(handlers::audio_transcription),
        )
        .route("/v1/image/infer", post(handlers::image_retrieval))
        // `image_retrieval` defaults to this alias.
        .route("/v1/infer", post(handlers::image_retrieval))
        .route("/v1/custom-multimodal", post(handlers::custom_multimodal))
        .route("/rag/api/prompt", post(handlers::solido_rag))
        .route("/reset_prefix_cache", post(handlers::reset_prefix_cache))
        // SGLang-compatible alias of /reset_prefix_cache.
        .route("/flush_cache", post(handlers::reset_prefix_cache))
        .route("/start_profile", post(handlers::start_profile))
        .route("/stop_profile", post(handlers::stop_profile))
        .route("/accuracy", get(handlers::accuracy_status))
        .route("/metrics", get(handlers::aiperf_mock_metrics))
        .route("/vllm/metrics", get(handlers::vllm_metrics))
        .route("/sglang/metrics", get(handlers::sglang_metrics))
        .route("/trtllm/metrics", get(handlers::trtllm_metrics))
        .route(
            "/dynamo_frontend/metrics",
            get(handlers::dynamo_frontend_metrics),
        )
        .route(
            "/dynamo_component/prefill/metrics",
            get(handlers::dynamo_prefill_metrics),
        )
        .route(
            "/dynamo_component/decode/metrics",
            get(handlers::dynamo_decode_metrics),
        )
        // Explicit DCGM routes avoid conflicts with the other metrics paths.
        .route("/dcgm1/metrics", get(handlers::dcgm_metrics_1))
        .route("/dcgm2/metrics", get(handlers::dcgm_metrics_2))
        .route(
            "/node_exporter/metrics",
            get(handlers::node_exporter_metrics),
        )
        .route("/v1/metrics", post(observability::receive_otel))
        .route(
            "/api/2.0/mlflow/experiments/get-by-name",
            get(observability::mlflow_get_experiment),
        )
        .route(
            "/api/2.0/mlflow/experiments/create",
            post(observability::mlflow_create_experiment),
        )
        .route(
            "/api/2.0/mlflow/runs/create",
            post(observability::mlflow_create_run),
        )
        .route(
            "/api/2.0/mlflow/runs/get",
            get(observability::mlflow_get_run),
        )
        .route(
            "/api/2.0/mlflow/runs/log-batch",
            post(observability::mlflow_log_batch),
        )
        .route(
            "/api/2.0/mlflow/runs/update",
            post(observability::mlflow_update_run),
        )
        .route(
            "/api/2.0/mlflow-artifacts/artifacts/{*path}",
            axum::routing::put(observability::mlflow_artifact),
        )
        .route("/api/wandb/runs", post(observability::receive_wandb))
        .route("/graphql", post(observability::wandb_graphql))
        .route(
            "/files/{entity}/{project}/{run}/file_stream",
            post(observability::wandb_file_stream),
        )
        .route(
            "/mock/wandb/upload/{token}",
            put(observability::wandb_upload),
        )
        // Large prompts can exceed axum's 2 MiB default before reaching a handler.
        .layer(DefaultBodyLimit::disable());

    // `/v1/responses` is POST-only by default. When `--websocket-agentic` is set
    // the agentic gateway GET upgrade is bound to the same path so the route
    // mirrors the real gateway's single-path dual-verb surface.
    let responses_route = if state.config.websocket_agentic {
        post(handlers::responses).get(crate::agentic::agentic_upgrade)
    } else {
        post(handlers::responses)
    };
    router = router.route("/v1/responses", responses_route);

    match state.config.websocket_mode {
        WebSocketMode::Disabled => {}
        WebSocketMode::TurnSerialized => {
            let route = if state.config.websocket_fragment_bytes > 0 {
                get(crate::websocket::turns_raw_upgrade)
            } else {
                get(crate::websocket::turns_upgrade)
            };
            router = router.route("/mock/websocket/turns", route);
        }
        WebSocketMode::Realtime => {
            let route = if state.config.websocket_fragment_bytes > 0 {
                get(crate::websocket::realtime_raw_upgrade)
            } else {
                get(crate::websocket::realtime_upgrade)
            };
            router = router.route("/mock/websocket/realtime", route);
        }
        WebSocketMode::Both => {
            let turns_route = if state.config.websocket_fragment_bytes > 0 {
                get(crate::websocket::turns_raw_upgrade)
            } else {
                get(crate::websocket::turns_upgrade)
            };
            let realtime_route = if state.config.websocket_fragment_bytes > 0 {
                get(crate::websocket::realtime_raw_upgrade)
            } else {
                get(crate::websocket::realtime_upgrade)
            };
            router = router
                .route("/mock/websocket/turns", turns_route)
                .route("/mock/websocket/realtime", realtime_route);
        }
    }
    if state.config.websocket_enabled() {
        router = router.route("/mock/websocket/captures", get(crate::websocket::captures));
    }
    if state.config.inference_ready_delay_seconds > 0.0 {
        router = router.layer(middleware::from_fn_with_state(
            state.clone(),
            inference_readiness_gate,
        ));
    }
    if state.config.has_deterministic_faults() || state.config.record_request_bodies {
        router = router.layer(middleware::from_fn_with_state(
            state.clone(),
            crate::request::capture::fault_and_record_request,
        ));
    }
    if state.config.request_capture_capacity > 0 {
        router = router.layer(middleware::from_fn_with_state(
            state.clone(),
            crate::request::capture::capture_request,
        ));
    }
    let router = with_inference_auth(router.with_state(state.clone()), &state.config);
    if state.config.access_logs {
        // Outermost, so requests rejected by the auth boundary are logged too.
        router.layer(middleware::from_fn(access_log))
    } else {
        router
    }
}

/// `--access-logs`: emit one `INFO` access-log line per request once the
/// response status is known. Shared with the Codex bridge router so the flag
/// covers every axum-served surface.
pub(crate) async fn access_log(request: Request, next: middleware::Next) -> Response {
    let method = request.method().clone();
    let path = request.uri().path().to_owned();
    let response = next.run(request).await;
    crate::http_core::log_access(method.as_str(), &path, response.status().as_u16());
    response
}

struct InferenceAuth {
    key: String,
    header_name: String,
}

/// Apply the same outermost auth boundary to mock and Codex bridge routers.
/// Rejected requests cannot enter capture, readiness, or upstream handlers.
pub(crate) fn with_inference_auth(router: Router, config: &MockServerConfig) -> Router {
    let Some(key) = config.api_key.as_ref() else {
        return router;
    };
    let auth = Arc::new(InferenceAuth {
        key: key.clone(),
        header_name: config.auth_header_name.to_ascii_lowercase(),
    });
    router.layer(middleware::from_fn_with_state(auth, inference_auth_gate))
}

/// Exact HTTP auth scope from the pinned oracle (62510dc2b).
const AUTH_PROTECTED_PATHS: &[&str] = &[
    "/generate",
    "/generate_stream",
    "/rag/api/prompt",
    "/rerank",
    "/v1/audio/transcriptions",
    "/v1/chat/completions",
    "/v1/chat/embeddings",
    "/v1/completions",
    "/v1/custom-multimodal",
    "/v1/embeddings",
    "/v1/image/infer",
    "/v1/images/edits",
    "/v1/images/generations",
    "/v1/infer",
    "/v1/messages",
    "/v1/ranking",
    "/v1/responses",
    "/v1/videos",
    "/v2/rerank",
];

async fn inference_auth_gate(
    axum::extract::State(auth): axum::extract::State<Arc<InferenceAuth>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let path = request.uri().path();
    if AUTH_PROTECTED_PATHS.contains(&path) || path.starts_with("/v1/videos/") {
        let key = &auth.key;
        let name = &auth.header_name;
        // ASGI folds repeated headers into a mapping, retaining the last value.
        let value = request.headers().get_all(name).iter().next_back();
        let authorized = value.is_some_and(|value| {
            // The oracle decodes ASGI headers as Latin-1, not UTF-8
            // (the pinned oracle, 62510dc2b); compare without allocating a string.
            let matches_key = |bytes: &[u8]| bytes.iter().copied().map(char::from).eq(key.chars());
            matches_key(value.as_bytes())
                || (name == "authorization"
                    && value
                        .as_bytes()
                        .strip_prefix(b"Bearer ")
                        .is_some_and(matches_key))
        });
        if !authorized {
            return (
                axum::http::StatusCode::UNAUTHORIZED,
                axum::Json(serde_json::json!({"error": "Unauthorized"})),
            )
                .into_response();
        }
    }
    next.run(request).await
}

/// The pin's `_INFERENCE_PATHS` (62510dc2b):
/// exactly these four routes are gated by `--inference-ready-delay-seconds`;
/// everything else (including `/v1/models`) serves during the window.
const INFERENCE_READY_GATED_PATHS: &[&str] = &[
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/messages",
];

/// Readiness gate (the pin): within the configured window the four
/// inference paths answer 503 with the oracle's exact error body.
async fn inference_readiness_gate(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let gated = INFERENCE_READY_GATED_PATHS.contains(&request.uri().path());
    let elapsed = state
        .start_wallclock
        .elapsed()
        .map(|d| d.as_secs_f64())
        .unwrap_or(f64::MAX);
    if gated && elapsed < state.config.inference_ready_delay_seconds {
        return (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(serde_json::json!({
                "error": "Model not ready: workers still loading weights"
            })),
        )
            .into_response();
    }
    next.run(request).await
}

pub fn build_state(config: MockServerConfig) -> Result<Arc<AppState>, AppStateError> {
    AppState::build(config)
}

/// Build state with a `--record-requests` recorder installed.
pub fn build_state_with_recorder(
    config: MockServerConfig,
    recorder: Option<Arc<crate::request::recorder::RequestRecorder>>,
) -> Result<Arc<AppState>, AppStateError> {
    AppState::build_with_request_recorder(config, recorder)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MockServerConfig;
    use axum::body::Body;
    use axum::http::{Request as HttpRequest, StatusCode};
    use tower::ServiceExt as _;

    fn router_with_access_logs(access_logs: bool) -> Router {
        let config = MockServerConfig {
            no_tokenizer: true,
            access_logs,
            ..MockServerConfig::default()
        }
        .apply_flags();
        // `build_engine_state` disables the DCGM sampler and batch scheduler,
        // which spawn Tokio tasks at build time; this test builds outside a
        // runtime.
        build_router(
            crate::http_core::build_engine_state(&config).expect("mock-server state builds"),
        )
    }

    /// Drive one request through the router on the calling thread so the
    /// thread-local capture subscriber sees the middleware's log line.
    fn get(router: Router, uri: &str) -> axum::response::Response {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        runtime
            .block_on(router.oneshot(HttpRequest::builder().uri(uri).body(Body::empty()).unwrap()))
            .expect("router serves the request")
    }

    #[test]
    fn access_logs_middleware_emits_one_line_per_request() {
        let (response, logs) =
            crate::tracing_capture::capture_logs(|| get(router_with_access_logs(true), "/health"));
        assert_eq!(response.status(), StatusCode::OK);
        assert!(logs.contains("/health"), "{logs}");
        assert!(logs.contains("status=200"), "{logs}");
    }

    #[test]
    fn router_is_silent_without_access_logs() {
        let (response, logs) =
            crate::tracing_capture::capture_logs(|| get(router_with_access_logs(false), "/health"));
        assert_eq!(response.status(), StatusCode::OK);
        assert!(!logs.contains("access"), "{logs}");
    }
}
