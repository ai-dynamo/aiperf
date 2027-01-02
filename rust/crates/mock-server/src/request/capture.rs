// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in bounded capture of raw HTTP requests for full-stack parity tests.

use std::collections::VecDeque;
use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use parking_lot::Mutex;

use crate::state::AppState;

const MAX_CAPTURE_BODY_BYTES: usize = 8 * 1024 * 1024;

fn body_read_error_response(error: axum::Error, limit_message: &'static str) -> Response {
    let is_limit = std::error::Error::source(&error)
        .is_some_and(|source| source.is::<http_body_util::LengthLimitError>());
    if is_limit {
        (StatusCode::PAYLOAD_TOO_LARGE, limit_message).into_response()
    } else {
        (StatusCode::BAD_REQUEST, "could not read request body").into_response()
    }
}

/// One raw request as received by the Axum frontend, before endpoint decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestCapture {
    /// HTTP method.
    pub method: String,
    /// URI path without query parameters.
    pub route: String,
    /// Ordered raw header names and values.
    pub headers: Vec<(String, Vec<u8>)>,
    /// Exact request body bytes.
    pub body: Vec<u8>,
    /// Monotonic instant this request reached the capture middleware.
    ///
    /// Lets a caller measure real elapsed time between two captured requests
    /// (e.g. a causally gated request and its predecessor) without depending
    /// on client-side artifacts, which a request dispatched off the exported
    /// run's own metrics path (e.g. graph-driven dispatch) never populates.
    pub received_at: std::time::Instant,
}

impl RequestCapture {
    /// Look up the first header value case-insensitively.
    pub fn header(&self, name: &str) -> Option<&[u8]> {
        self.headers
            .iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_slice())
    }

    /// Whether this capture is a periodic metrics scrape rather than benchmark traffic.
    pub fn is_metrics_scrape(&self) -> bool {
        self.method == "GET" && self.route.ends_with("/metrics")
    }
}

pub(crate) struct RequestCaptureStore {
    capacity: usize,
    captures: Mutex<VecDeque<RequestCapture>>,
}

impl RequestCaptureStore {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            captures: Mutex::new(VecDeque::with_capacity(capacity)),
        }
    }

    fn push(&self, capture: RequestCapture) {
        if self.capacity == 0 {
            return;
        }
        let mut captures = self.captures.lock();
        if captures.len() == self.capacity {
            let oldest_metrics = captures.iter().position(RequestCapture::is_metrics_scrape);
            if capture.is_metrics_scrape() && oldest_metrics.is_none() {
                // A healthy run's post-request scrapes must not erase the
                // benchmark requests its capture was enabled to inspect.
                return;
            }
            // Prefer replacing the oldest scrape. With no retained scrape,
            // ordinary traffic falls back to FIFO eviction.
            let _ = captures.remove(oldest_metrics.unwrap_or(0));
        }
        captures.push_back(capture);
    }

    pub(crate) fn snapshot(&self) -> Vec<RequestCapture> {
        self.captures.lock().iter().cloned().collect()
    }

    pub(crate) fn clear(&self) {
        self.captures.lock().clear();
    }
}

pub(crate) async fn capture_request(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    let (parts, body) = request.into_parts();
    let body = match to_bytes(body, MAX_CAPTURE_BODY_BYTES).await {
        Ok(body) => body,
        Err(error) => {
            return body_read_error_response(error, "request capture body limit is 8 MiB");
        }
    };
    state.request_capture_store.push(RequestCapture {
        method: parts.method.to_string(),
        route: parts.uri.path().to_string(),
        headers: parts
            .headers
            .iter()
            .map(|(name, value)| (name.as_str().to_string(), value.as_bytes().to_vec()))
            .collect(),
        body: body.to_vec(),
        received_at: std::time::Instant::now(),
    });
    next.run(Request::from_parts(parts, Body::from(body))).await
}

/// JSON inference routes supported by deterministic faults/body recording.
/// Management, multipart media, exporter and WebSocket traffic are excluded.
pub(crate) fn is_json_inference_route(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/responses"
            | "/v1/messages"
            | "/v1/embeddings"
            | "/v1/chat/embeddings"
            | "/openai/v1/chat/completions"
            | "/openai/v1/completions"
            | "/openai/v1/embeddings"
            | "/inference/v1/generate"
            | "/sglang/generate"
            | "/api/generate"
            | "/api/chat"
            | "/api/embed"
            | "/api/embeddings"
            | "/v1/ranking"
            | "/rerank"
            | "/v2/rerank"
            | "/generate"
            | "/generate_stream"
            | "/v1/images/generations"
            | "/v1/image/infer"
            | "/v1/infer"
            | "/v1/custom-multimodal"
            | "/rag/api/prompt"
    )
}

fn contains_input_text(value: &serde_json::Value, needle: &str) -> bool {
    fn contains(value: &serde_json::Value, needle: &str) -> bool {
        match value {
            serde_json::Value::String(text) => text.contains(needle),
            serde_json::Value::Array(items) => items.iter().any(|item| contains(item, needle)),
            serde_json::Value::Object(fields) => fields.values().any(|item| contains(item, needle)),
            _ => false,
        }
    }
    ["input", "prompt", "messages", "query", "text"]
        .iter()
        .filter_map(|key| value.get(key))
        .any(|input| contains(input, needle))
}

/// Bound and decode before dispatch so rejected calls are captured too.
/// Counters advance for valid JSON arrivals per route, not successful replies;
/// concurrent requests are ordered by acquisition of the short counter lock.
pub(crate) async fn fault_and_record_request(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    if request.method() != axum::http::Method::POST
        || !is_json_inference_route(request.uri().path())
    {
        return next.run(request).await;
    }
    let (parts, body) = request.into_parts();
    let body = match to_bytes(body, MAX_CAPTURE_BODY_BYTES).await {
        Ok(body) => body,
        Err(error) => {
            return body_read_error_response(error, "fault/body recording limit is 8 MiB");
        }
    };
    let value = serde_json::from_slice::<serde_json::Value>(&body).ok();
    let path = parts.uri.path();
    let selected = state
        .config
        .fail_endpoint
        .as_deref()
        .is_none_or(|endpoint| endpoint == path);
    let fail = if selected && state.config.has_deterministic_faults() && value.is_some() {
        let call = {
            let mut counts = state.fault_call_counts.lock();
            let count = counts.entry(path.to_owned()).or_default();
            *count = count.saturating_add(1);
            *count
        };
        state.config.fail_request == Some(call)
            || state
                .config
                .fail_when_input_contains
                .as_deref()
                .is_some_and(|needle| {
                    value
                        .as_ref()
                        .is_some_and(|value| contains_input_text(value, needle))
                })
    } else {
        false
    };
    let endpoint = path.to_owned();
    // Capture headers before `parts` is moved into the replayed request. The
    // HTTP layer reports names lowercased and in wire order; values are
    // decoded as UTF-8 lossily. Only built when the opt-in flag is set.
    let recorded_headers = state.config.record_request_headers.then(|| {
        parts
            .headers
            .iter()
            .map(|(name, value)| {
                (
                    name.as_str().to_string(),
                    String::from_utf8_lossy(value.as_bytes()).into_owned(),
                )
            })
            .collect::<Vec<_>>()
    });
    let response = if fail {
        let error = state.config.fail_body.clone().unwrap_or_else(|| serde_json::json!({
            "error": {"message":"Deterministic mock failure", "type":"invalid_request_error", "param":null, "code":"mock_failure"}
        }));
        // Config resolution validates the status; programmatic callers fail closed.
        let status = StatusCode::from_u16(state.config.fail_status.unwrap_or(400))
            .ok()
            .filter(|status| status.is_client_error() || status.is_server_error())
            .unwrap_or(StatusCode::BAD_REQUEST);
        (status, axum::Json(error)).into_response()
    } else {
        next.run(Request::from_parts(parts, Body::from(body))).await
    };
    if state.config.record_request_bodies
        && let (Some(recorder), Some(value)) = (&state.request_recorder, value)
    {
        recorder.record_body(
            &endpoint,
            &value,
            response.status().as_u16(),
            recorded_headers.as_deref(),
        );
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn body_read_refusals_distinguish_size_limits_from_io_errors() {
        let limit_error = to_bytes(
            Body::from(vec![b'x'; MAX_CAPTURE_BODY_BYTES + 1]),
            MAX_CAPTURE_BODY_BYTES,
        )
        .await
        .unwrap_err();
        assert_eq!(
            body_read_error_response(limit_error, "limit is 8 MiB").status(),
            StatusCode::PAYLOAD_TOO_LARGE
        );
        let failed = Body::from_stream(futures::stream::iter([Err::<bytes::Bytes, _>(
            std::io::Error::other("simulated transfer failure"),
        )]));
        let io_error = to_bytes(failed, MAX_CAPTURE_BODY_BYTES).await.unwrap_err();
        let response = body_read_error_response(io_error, "limit is 8 MiB");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let text = to_bytes(response.into_body(), 128).await.unwrap();
        assert_eq!(text.as_ref(), b"could not read request body");
    }

    #[tokio::test]
    async fn fault_body_limit_also_applies_to_unselected_json_inference_routes() {
        use tower::ServiceExt;
        let config = crate::config::MockServerConfig {
            fast: true,
            no_tokenizer: true,
            fail_request: Some(1),
            fail_endpoint: Some("/v1/responses".into()),
            ..Default::default()
        };
        let router = crate::app::build_router(
            crate::app::build_state(config).expect("mock-server state builds"),
        );
        let request = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(vec![b'x'; MAX_CAPTURE_BODY_BYTES + 1]))
            .unwrap();
        assert_eq!(
            router.oneshot(request).await.unwrap().status(),
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }

    fn capture(body: u8, received_at: std::time::Instant) -> RequestCapture {
        RequestCapture {
            method: "POST".into(),
            route: "/v1/chat/completions".into(),
            headers: vec![("content-type".into(), b"application/json".to_vec())],
            body: vec![body],
            received_at,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn metrics_scrapes_cannot_evict_benchmark_request_captures() {
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let store = RequestCaptureStore::new(2);
        let metrics = |route: &str| RequestCapture {
            method: "GET".into(),
            route: route.into(),
            headers: Vec::new(),
            body: Vec::new(),
            received_at: now,
        };

        store.push(metrics("/metrics"));
        store.push(capture(1, now));
        assert_eq!(store.snapshot()[0].route, "/metrics");

        store.push(capture(2, now));
        store.push(metrics("/metrics"));
        assert_eq!(
            store
                .snapshot()
                .iter()
                .map(|capture| capture.body[0])
                .collect::<Vec<_>>(),
            [1, 2]
        );

        store.push(capture(3, now));
        store.push(metrics("/dcgm1/metrics"));
        assert_eq!(
            store
                .snapshot()
                .iter()
                .map(|capture| capture.body[0])
                .collect::<Vec<_>>(),
            [2, 3]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn saturated_mixed_store_replaces_metrics_in_arrival_order() {
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let store = RequestCaptureStore::new(3);
        let metrics = || RequestCapture {
            method: "GET".into(),
            route: "/v1/metrics".into(),
            headers: Vec::new(),
            body: Vec::new(),
            received_at: now,
        };

        store.push(capture(1, now));
        store.push(metrics());
        store.push(capture(2, now));
        store.push(capture(3, now));
        assert_eq!(
            store
                .snapshot()
                .iter()
                .map(|capture| capture.body[0])
                .collect::<Vec<_>>(),
            [1, 2, 3]
        );

        store.clear();
        store.push(capture(1, now));
        store.push(metrics());
        store.push(capture(2, now));
        store.push(metrics());
        assert_eq!(
            store
                .snapshot()
                .iter()
                .map(|capture| capture.route.as_str())
                .collect::<Vec<_>>(),
            [
                "/v1/chat/completions",
                "/v1/chat/completions",
                "/v1/metrics"
            ]
        );

        store.clear();
        store.push(capture(1, now));
        store.push(capture(2, now));
        store.push(capture(3, now));
        let mut export = metrics();
        export.method = "POST".into();
        store.push(export);
        let snapshot = store.snapshot();
        assert_eq!(snapshot[0].body[0], 2);
        assert_eq!(snapshot[1].body[0], 3);
        assert_eq!(snapshot[2].method, "POST");
        assert_eq!(snapshot[2].route, "/v1/metrics");
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_store_retains_arrival_order_and_can_be_cleared() {
        let now = crate::paused_clock::PausedClock::new().epoch().into_std();
        let store = RequestCaptureStore::new(2);
        store.push(capture(1, now));
        store.push(capture(2, now));
        store.push(capture(3, now));

        assert_eq!(
            store
                .snapshot()
                .iter()
                .map(|capture| capture.body[0])
                .collect::<Vec<_>>(),
            [2, 3]
        );
        assert_eq!(
            store.snapshot()[0].header("Content-Type"),
            Some(b"application/json".as_slice())
        );
        store.clear();
        assert!(store.snapshot().is_empty());
    }
}
