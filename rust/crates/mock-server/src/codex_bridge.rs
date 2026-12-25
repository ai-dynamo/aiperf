// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in, credential-backed chat façade for the ChatGPT Codex Responses wire.
//! This is real inference, not a simulated benchmark target. Bind only to trusted
//! loopback or a container gateway: callers can exercise the account's authority.

use crate::MockServerConfig;
use crate::handlers::MockJson;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::{get, post},
};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashMap, io::Read, sync::Arc, time::Duration};

const UPSTREAM: &str = "https://chatgpt.com/backend-api/codex/responses";
const LIMIT: usize = 4 * 1024 * 1024;

struct Bridge {
    client: reqwest::Client,
    token: String,
    account: String,
    model: String,
    #[cfg(test)]
    upstream: Option<String>,
}

impl Bridge {
    fn upstream(&self) -> &str {
        #[cfg(test)]
        if let Some(upstream) = &self.upstream {
            return upstream;
        }
        UPSTREAM
    }
}

#[derive(Deserialize)]
struct Auth {
    tokens: Tokens,
}
#[derive(Deserialize)]
struct Tokens {
    access_token: String,
    account_id: String,
}

fn credentials() -> anyhow::Result<Tokens> {
    let path = std::env::var_os("AIPERF_CODEX_AUTH_FILE")
        .ok_or_else(|| anyhow::anyhow!("AIPERF_CODEX_AUTH_FILE must name the credential JSON"))?;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options
        .open(path)
        .map_err(|_| anyhow::anyhow!("cannot open credential file"))?;
    let metadata = file.metadata()?;
    anyhow::ensure!(
        metadata.is_file() && metadata.len() <= 65536,
        "credential file must be a bounded regular file"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        anyhow::ensure!(
            metadata.mode() & 0o077 == 0 && metadata.uid() == unsafe { libc::geteuid() },
            "credential file must be private and owned by this user"
        );
    }
    let mut bytes = Vec::new();
    file.take(65537).read_to_end(&mut bytes)?;
    anyhow::ensure!(bytes.len() <= 65536, "credential file exceeds limit");
    let auth: Auth =
        serde_json::from_slice(&bytes).map_err(|_| anyhow::anyhow!("invalid credential JSON"))?;
    anyhow::ensure!(
        !auth.tokens.access_token.is_empty() && !auth.tokens.account_id.is_empty(),
        "missing credential fields"
    );
    Ok(auth.tokens)
}

/// Serve the dedicated bridge router using the mock server's listener/TLS stack.
/// The upstream URL is fixed: request input cannot redirect account credentials.
pub async fn serve(config: &MockServerConfig) -> anyhow::Result<()> {
    let host: std::net::IpAddr = config.host.parse()?;
    anyhow::ensure!(
        !host.is_unspecified() && !host.is_multicast(),
        "bridge requires a specific trusted bind address, not a wildcard"
    );
    let tokens = credentials()?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(600))
        .build()?;
    let bridge = Arc::new(Bridge {
        client,
        token: tokens.access_token,
        account: tokens.account_id,
        model: "gpt-6-luna".into(),
        #[cfg(test)]
        upstream: None,
    });
    let router = router(bridge, config);
    let addr = std::net::SocketAddr::new(host, config.port);
    tracing::info!(%addr, "Codex bridge: real inference; trusted callers only; upstream token caps are not enforced");
    // Never `SO_REUSEPORT`: another same-user process joining this port would
    // receive part of the credential-backed bridge's traffic (main rejects
    // `--reuse-port` with `--codex-bridge`).
    let listener = crate::listener::build_listener(addr, false)?;
    crate::listener::announce_listening(listener.local_addr()?);
    crate::tls::serve_http(
        listener,
        router,
        crate::tls::build_acceptor(config)?,
        config.max_concurrent_streams,
    )
    .await?;
    Ok(())
}

fn router(bridge: Arc<Bridge>, config: &MockServerConfig) -> Router {
    let router = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(LIMIT))
        .with_state(bridge);
    let router = crate::app::with_inference_auth(router, config);
    if config.access_logs {
        // The bridge builds its own router, so `--access-logs` must be layered
        // here too or the flag is silently inert under `--codex-bridge`.
        router.layer(axum::middleware::from_fn(crate::app::access_log))
    } else {
        router
    }
}
async fn models(State(b): State<Arc<Bridge>>) -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":b.model,"object":"model","created":0,"owned_by":"chatgpt"}]}),
    )
}
fn error(status: axum::http::StatusCode, message: &str) -> Response {
    (status, Json(json!({"error":{"message":message,"type":"invalid_request_error","code":status.as_u16().to_string(),"param":null}}))).into_response()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatRequest {
    model: String,
    messages: Vec<Value>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    reasoning_effort: Option<String>,
    // Accepted chat caps are deliberately dropped: Codex rejects output caps.
    max_tokens: Option<u64>,
    max_completion_tokens: Option<u64>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    presence_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

fn message_text(content: &Value) -> Result<Option<String>, &'static str> {
    if content.is_null() {
        return Ok(None);
    }
    if let Some(text) = content.as_str() {
        return Ok(Some(text.into()));
    }
    if let Some(parts) = content.as_array() {
        let mut text = String::new();
        for part in parts {
            if part["type"] != "text" {
                return Err("bridge supports text-only content parts");
            }
            text.push_str(part["text"].as_str().ok_or("text part requires text")?);
        }
        return Ok(Some(text));
    }
    Err("message content must be text or text parts")
}

fn finish_reason(response: &Value, has_calls: bool) -> Result<&'static str, &'static str> {
    if response["status"] == "incomplete" {
        return match response["incomplete_details"]["reason"].as_str() {
            Some("max_output_tokens") => Ok("length"),
            Some("content_filter") => Ok("content_filter"),
            _ => Err("upstream incomplete response without supported reason"),
        };
    }
    Ok(if has_calls { "tool_calls" } else { "stop" })
}

fn object_keys(value: &Value, allowed: &[&str]) -> Result<(), &'static str> {
    let object = value.as_object().ok_or("expected an object")?;
    if object.keys().any(|key| !allowed.contains(&key.as_str())) {
        return Err("unsupported nested request field");
    }
    Ok(())
}

fn terminal(response: &Value, typ: &str) -> Result<(), &'static str> {
    if response["id"].as_str().is_none_or(str::is_empty)
        || !response["output"].is_array()
        || response["status"].as_str()
            != Some(if typ == "response.incomplete" {
                "incomplete"
            } else {
                "completed"
            })
    {
        return Err("malformed upstream terminal response");
    }
    if let Some(u) = response.get("usage") {
        if !u.is_object() {
            return Err("malformed upstream usage");
        }
        for key in ["input_tokens", "output_tokens", "total_tokens"] {
            if u.get(key).is_some_and(|v| v.as_u64().is_none()) {
                return Err("malformed upstream usage count");
            }
        }
    }
    Ok(())
}

fn translate(r: &ChatRequest) -> Result<Value, &'static str> {
    let mut input = Vec::new();
    for m in &r.messages {
        object_keys(
            m,
            &["role", "content", "tool_calls", "tool_call_id", "name"],
        )?;
        if m.get("tool_calls").is_some_and(|v| !v.is_array()) {
            return Err("tool_calls must be an array");
        }
        if m.get("tool_calls").is_some() && m["role"] != "assistant" {
            return Err("tool_calls require assistant role");
        }
        let role = m["role"].as_str().ok_or("message role is required")?;
        if role == "tool" {
            input.push(json!({"type":"function_call_output","call_id":m["tool_call_id"].as_str().ok_or("tool_call_id required")?,"output":message_text(&m["content"])?.ok_or("tool output must be text")?}));
            continue;
        }
        if !matches!(role, "system" | "developer" | "user" | "assistant") {
            return Err("unsupported message role");
        }
        if let Some(text) = message_text(&m["content"])? {
            input.push(json!({"role":if role=="system" {"developer"} else {role},"content":text}));
        }
        if let Some(calls) = m["tool_calls"].as_array() {
            for t in calls {
                object_keys(t, &["id", "type", "function"])?;
                if t["type"] != "function" {
                    return Err("tool call type must be function");
                }
                let f = &t["function"];
                object_keys(f, &["name", "arguments"])?;
                let arguments = f["arguments"]
                    .as_str()
                    .ok_or("function arguments must be JSON text")?;
                serde_json::from_str::<Value>(arguments)
                    .map_err(|_| "invalid function arguments JSON")?;
                input.push(json!({"type":"function_call","call_id":t["id"].as_str().ok_or("function call id required")?,"name":f["name"].as_str().ok_or("function name required")?,"arguments":arguments}));
            }
        }
    }
    let mut body = json!({"model":r.model,"store":false,"stream":true,"input":input});
    if let Some(tools) = &r.tools {
        let tools = tools.iter().map(|t| {
            object_keys(t, &["type", "function"])?;
            if t["type"] != "function" { return Err("only function tools are supported"); }
            let f=&t["function"];
            object_keys(f, &["name", "description", "parameters", "strict"])?;
            if f.get("parameters").is_some_and(|v|!v.is_object()) || f.get("description").is_some_and(|v|!v.is_string()) || f.get("strict").is_some_and(|v|!v.is_boolean()) { return Err("invalid function definition"); }
            let parameters = f.get("parameters").cloned().unwrap_or_else(||json!({"type":"object","properties":{},"additionalProperties":false}));
            let mut v=json!({"type":"function","name":f["name"].as_str().ok_or("function name required")?,"parameters":parameters});
            for key in ["description","strict"] { if let Some(x)=f.get(key) { v[key]=x.clone(); } }
            Ok(v)
        }).collect::<Result<Vec<_>,_>>()?;
        body["tools"] = json!(tools);
    }
    if let Some(choice) = &r.tool_choice {
        body["tool_choice"] = if choice.is_string() {
            choice.clone()
        } else if choice["type"] == "function" {
            json!({"type":"function","name":choice["function"]["name"].as_str().ok_or("tool choice name required")?})
        } else {
            return Err("unsupported tool choice");
        };
    }
    // Parallel-tool policy is absent from the Codex allowlist; disclose its drop.
    if let Some(effort) = &r.reasoning_effort {
        body["reasoning"] = json!({"effort":effort});
    }
    let _ = (
        &r.max_tokens,
        &r.max_completion_tokens,
        &r.temperature,
        &r.top_p,
    );
    Ok(body)
}

/// SSE framing retains raw bytes until a complete frame exists, including UTF-8.
#[derive(Default)]
struct Frames {
    pending: Vec<u8>,
}
impl Frames {
    fn push(&mut self, bytes: &[u8]) -> Result<Vec<Value>, &'static str> {
        self.pending.extend_from_slice(bytes);
        if self.pending.len() > LIMIT {
            return Err("upstream SSE frame exceeds limit");
        }
        let mut events = Vec::new();
        loop {
            let lf = self
                .pending
                .windows(2)
                .position(|w| w == b"\n\n")
                .map(|i| (i, 2));
            let crlf = self
                .pending
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|i| (i, 4));
            let end = lf.into_iter().chain(crlf).min_by_key(|(i, _)| *i);
            let Some((end, sep)) = end else { break };
            let raw = self.pending.drain(..end + sep).collect::<Vec<_>>();
            let frame = std::str::from_utf8(&raw).map_err(|_| "invalid upstream UTF-8")?;
            let data = frame
                .lines()
                .filter_map(|l| {
                    l.strip_prefix("data:")
                        .map(|s| s.strip_prefix(' ').unwrap_or(s))
                })
                .collect::<Vec<_>>()
                .join("\n");
            if !data.is_empty() && data != "[DONE]" {
                events
                    .push(serde_json::from_str(&data).map_err(|_| "invalid upstream event JSON")?);
            }
        }
        Ok(events)
    }
}
#[derive(Default)]
struct Conversion {
    id: String,
    calls: HashMap<String, usize>,
    completed: bool,
    failed: bool,
}
impl Conversion {
    fn event(&mut self, e: &Value, model: &str, include_usage: bool) -> Vec<Value> {
        if let Some(id) = e["response"]["id"].as_str() {
            self.id = id.into();
        }
        let typ = e["type"].as_str().unwrap_or("");
        let mut delta = None;
        if typ == "response.output_text.delta" {
            delta = Some(json!({"content":e["delta"]}));
        }
        if typ == "response.refusal.delta" {
            delta = Some(json!({"refusal":e["delta"]}));
        }
        if typ == "response.output_item.added" && e["item"]["type"] == "function_call" {
            if self.calls.len() >= 128 {
                self.failed = true;
                return vec![
                    json!({"error":{"message":"upstream function call limit exceeded","type":"server_error"}}),
                ];
            }
            let item = &e["item"];
            let index = self.calls.len();
            self.calls
                .insert(item["id"].as_str().unwrap_or("").into(), index);
            delta = Some(
                json!({"tool_calls":[{"index":index,"id":item["call_id"],"type":"function","function":{"name":item["name"],"arguments":""}}]}),
            );
        }
        if typ == "response.function_call_arguments.delta"
            && let Some(index) = e["item_id"].as_str().and_then(|id| self.calls.get(id))
        {
            delta =
                Some(json!({"tool_calls":[{"index":index,"function":{"arguments":e["delta"]}}]}));
        }
        if let Some(delta) = delta {
            return vec![chunk(&self.id, model, delta, None)];
        }
        if typ == "response.completed" || typ == "response.incomplete" {
            if let Err(message) = terminal(&e["response"], typ) {
                self.failed = true;
                return vec![json!({"error":{"message":message,"type":"server_error"}})];
            }
            self.completed = true;
            let reason = match finish_reason(&e["response"], !self.calls.is_empty()) {
                Ok(reason) => reason,
                Err(message) => {
                    self.completed = false;
                    self.failed = true;
                    return vec![json!({"error":{"message":message,"type":"server_error"}})];
                }
            };
            let mut out = vec![chunk(&self.id, model, json!({}), Some(reason))];
            if include_usage && e["response"].get("usage").is_some() {
                let mut c = chunk(&self.id, model, json!({}), None);
                c["choices"] = json!([]);
                c["usage"] = usage(&e["response"]["usage"]);
                out.push(c);
            }
            return out;
        }
        if typ == "error" || typ == "response.failed" {
            self.failed = true;
            return vec![
                json!({"error":{"message":"upstream response failed","type":"server_error"}}),
            ];
        }
        vec![]
    }
}
fn chunk(id: &str, model: &str, delta: Value, finish: Option<&str>) -> Value {
    json!({"id":id,"object":"chat.completion.chunk","created":0,"model":model,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
}
fn usage(u: &Value) -> Value {
    let mut v = json!({});
    for (input, output) in [
        ("input_tokens", "prompt_tokens"),
        ("output_tokens", "completion_tokens"),
        ("total_tokens", "total_tokens"),
    ] {
        if let Some(count) = u.get(input) {
            v[output] = count.clone();
        }
    }
    if let Some(d) = u.get("input_tokens_details") {
        v["prompt_tokens_details"] = d.clone();
    }
    if let Some(d) = u.get("output_tokens_details") {
        v["completion_tokens_details"] = d.clone();
    }
    v
}
fn aggregate(r: &Value, model: &str) -> Value {
    let mut text = String::new();
    let mut refusal = String::new();
    let mut calls = Vec::new();
    if let Some(items) = r["output"].as_array() {
        for item in items {
            if item["type"] == "function_call" {
                calls.push(json!({"id":item["call_id"],"type":"function","function":{"name":item["name"],"arguments":item["arguments"]}}));
            }
            if let Some(content) = item["content"].as_array() {
                for c in content {
                    if c["type"] == "output_text" {
                        text.push_str(c["text"].as_str().unwrap_or(""));
                    }
                    if c["type"] == "refusal" {
                        refusal.push_str(c["refusal"].as_str().unwrap_or(""));
                    }
                }
            }
        }
    }
    let mut message =
        json!({"role":"assistant","content":if text.is_empty() {Value::Null} else {json!(text)}});
    let reason = finish_reason(r, !calls.is_empty()).unwrap_or("stop");
    if !calls.is_empty() {
        message["tool_calls"] = json!(calls);
    }
    if !refusal.is_empty() {
        message["refusal"] = json!(refusal);
    }
    let mut completion = json!({"id":r["id"],"object":"chat.completion","created":0,"model":model,"choices":[{"index":0,"message":message,"finish_reason":reason}]});
    if let Some(u) = r.get("usage") {
        completion["usage"] = usage(u);
    }
    completion
}

fn disclose_drops(r: &ChatRequest) {
    use std::sync::atomic::{AtomicU8, Ordering};
    static WARNED: AtomicU8 = AtomicU8::new(0);
    let fields = [
        ("temperature", r.temperature),
        ("top_p", r.top_p),
        ("presence_penalty", r.presence_penalty),
        ("frequency_penalty", r.frequency_penalty),
        (
            "parallel_tool_calls",
            r.parallel_tool_calls.map(|v| u8::from(v) as f64),
        ),
        ("max_tokens", r.max_tokens.map(|n| n as f64)),
        (
            "max_completion_tokens",
            r.max_completion_tokens.map(|n| n as f64),
        ),
    ];
    for (index, (field, value)) in fields.into_iter().enumerate() {
        if let Some(value) = value {
            let mask = 1 << index;
            if WARNED.fetch_or(mask, Ordering::Relaxed) & mask == 0 {
                tracing::warn!(
                    field,
                    value,
                    "field not forwarded: upstream Codex allowlist; measured configuration differs"
                );
            }
            tracing::debug!(
                field,
                value,
                forwarded = false,
                "Codex dropped request field"
            );
        }
    }
}

fn exchange_metadata(exchange: &str, status: u16, response: &Value, finish: &str) {
    tracing::info!(
        exchange,
        upstream_status = status,
        downstream_finish_reason = finish,
        prompt_tokens = response["usage"]["input_tokens"].as_u64(),
        completion_tokens = response["usage"]["output_tokens"].as_u64(),
        total_tokens = response["usage"]["total_tokens"].as_u64(),
        "Codex exchange completion metadata"
    );
}

async fn chat(
    State(b): State<Arc<Bridge>>,
    request: Result<MockJson<ChatRequest>, crate::handlers::AppError>,
) -> Response {
    let r = match request {
        Ok(MockJson(r)) => r,
        Err(e) => {
            return error(e.status, "invalid chat request JSON or unsupported fields");
        }
    };
    disclose_drops(&r);
    // Correlates this exchange's request, upstream and completion log lines
    // with the mock's own per-call request-id scheme rather than fresh entropy.
    let exchange = crate::handlers::make_request_id("codex");
    tracing::info!(
        exchange,
        max_tokens = r.max_tokens,
        max_completion_tokens = r.max_completion_tokens,
        cap_forwarded = false,
        "Codex exchange request metadata"
    );
    if r.model != b.model {
        return error(axum::http::StatusCode::NOT_FOUND, "unknown bridge model");
    }
    let body = match translate(&r) {
        Ok(x) => x,
        Err(e) => return error(axum::http::StatusCode::BAD_REQUEST, e),
    };
    let upstream = match b
        .client
        .post(b.upstream())
        .bearer_auth(&b.token)
        .header("chatgpt-account-id", &b.account)
        .header("OpenAI-Beta", "responses=experimental")
        .json(&body)
        .send()
        .await
    {
        Ok(x) => x,
        Err(_) => {
            return error(
                axum::http::StatusCode::BAD_GATEWAY,
                "upstream connection failed",
            );
        }
    };
    let upstream_status = upstream.status().as_u16();
    tracing::info!(
        exchange,
        upstream_status,
        "Codex exchange upstream metadata"
    );
    if !upstream.status().is_success() {
        // Never reflect upstream bodies: account/credential fragments can occur in errors.
        return error(upstream.status(), "upstream rejected the request");
    }
    // The Codex backend sometimes omits Content-Type on valid SSE responses.
    // Absent headers are admitted only to the strict bounded SSE decoder below.
    if upstream.headers().get("content-type").is_some_and(|v| {
        v.to_str().map_or(true, |v| {
            !v.to_ascii_lowercase().starts_with("text/event-stream")
        })
    }) {
        return error(
            axum::http::StatusCode::BAD_GATEWAY,
            "upstream did not return SSE",
        );
    }
    let include = r.stream_options.as_ref().is_some_and(|x| x.include_usage);
    if r.stream {
        let stream = async_stream::stream! {
            let mut bytes=upstream.bytes_stream();let mut frames=Frames::default();let mut conversion=Conversion::default();
            while let Some(part)=bytes.next().await {
                let events=match part { Ok(p)=>frames.push(&p),Err(_)=>Err("upstream stream failed") };
                let events=match events {Ok(e)=>e,Err(e)=>{yield Ok::<Event,std::convert::Infallible>(Event::default().data(json!({"error":{"message":e,"type":"server_error"}}).to_string()));return;}};
                for e in events {
                    for c in conversion.event(&e,&r.model,include) { yield Ok(Event::default().data(c.to_string())); }
                    if conversion.completed {
                        let finish = finish_reason(&e["response"], !conversion.calls.is_empty()).unwrap_or("unknown");
                        exchange_metadata(&exchange, upstream_status, &e["response"], finish);
                        yield Ok(Event::default().data("[DONE]"));return;
                    }
                    if conversion.failed { return; }
                }
            }
            yield Ok(Event::default().data(json!({"error":{"message":"upstream ended without completion","type":"server_error"}}).to_string()));
        };
        Sse::new(stream).into_response()
    } else {
        let mut bytes = upstream.bytes_stream();
        let mut frames = Frames::default();
        while let Some(part) = bytes.next().await {
            let events = match part {
                Ok(p) => frames.push(&p),
                Err(_) => Err("upstream stream failed"),
            };
            let events = match events {
                Ok(e) => e,
                Err(e) => return error(axum::http::StatusCode::BAD_GATEWAY, e),
            };
            for e in events {
                if matches!(
                    e["type"].as_str(),
                    Some("response.completed" | "response.incomplete")
                ) {
                    if let Err(message) = terminal(&e["response"], e["type"].as_str().unwrap_or(""))
                    {
                        return error(axum::http::StatusCode::BAD_GATEWAY, message);
                    }
                    if let Err(message) = finish_reason(&e["response"], false) {
                        return error(axum::http::StatusCode::BAD_GATEWAY, message);
                    }
                    let completion = aggregate(&e["response"], &r.model);
                    exchange_metadata(
                        &exchange,
                        upstream_status,
                        &e["response"],
                        completion["choices"][0]["finish_reason"]
                            .as_str()
                            .unwrap_or("unknown"),
                    );
                    return Json(completion).into_response();
                }
                if matches!(e["type"].as_str(), Some("error" | "response.failed")) {
                    return error(
                        axum::http::StatusCode::BAD_GATEWAY,
                        "upstream response failed",
                    );
                }
            }
        }
        error(
            axum::http::StatusCode::BAD_GATEWAY,
            "upstream ended without completion",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_utf8_and_crlf_frames() {
        let wire =
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"雪\"}\r\n\r\n".as_bytes();
        for split in 0..wire.len() {
            let mut f = Frames::default();
            let mut events = f.push(&wire[..split]).unwrap();
            events.extend(f.push(&wire[split..]).unwrap());
            assert_eq!(events[0]["delta"], "雪");
        }
    }
    #[test]
    fn tools_both_directions_and_caps() {
        let r:ChatRequest=serde_json::from_value(json!({"model":"gpt-6-luna","max_completion_tokens":256,"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"call_a","type":"function","function":{"name":"bash","arguments":"{\"command\":\"pwd\"}"}}]},{"role":"tool","tool_call_id":"call_a","content":"/tmp"}],"tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}]})).unwrap();
        let u = translate(&r).unwrap();
        assert_eq!(u["input"][0]["type"], "function_call");
        assert_eq!(u["input"][1]["type"], "function_call_output");
        assert_eq!(u["tools"][0]["name"], "bash");
        assert_eq!(u["stream"], true);
        assert_eq!(u["store"], false);
        assert!(u.get("max_output_tokens").is_none());
        let mut c = Conversion::default();
        let a=c.event(&json!({"type":"response.output_item.added","item":{"id":"fc_a","call_id":"call_a","type":"function_call","name":"bash"}}),"gpt-6-luna",true);
        assert_eq!(a[0]["choices"][0]["delta"]["tool_calls"][0]["id"], "call_a");
        let a = c.event(
            &json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","delta":"{}"}),
            "gpt-6-luna",
            true,
        );
        assert_eq!(
            a[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
            "{}"
        );
        let a=c.event(&json!({"type":"response.completed","response":{"id":"resp_a","status":"completed","output":[],"usage":{"input_tokens":2,"output_tokens":3,"total_tokens":5}}}),"gpt-6-luna",true);
        assert_eq!(a[0]["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(a[1]["usage"]["total_tokens"], 5);
        assert!(c.completed);
    }
    #[tokio::test]
    async fn keyed_bridge_enforces_shared_inference_auth_before_handler() {
        use tower::ServiceExt;
        let bridge = Arc::new(Bridge {
            client: reqwest::Client::builder().no_proxy().build().unwrap(),
            token: "fake".into(),
            account: "fake".into(),
            model: "gpt-6-luna".into(),
            upstream: None,
        });
        let config = MockServerConfig {
            api_key: Some("incoming-key".into()),
            ..MockServerConfig::default()
        };
        let keyed = router(bridge.clone(), &config);
        for header in [None, Some("wrong"), Some("Bearer incoming-key")] {
            let mut request = axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json");
            if let Some(value) = header {
                request = request.header("authorization", value);
            }
            let response = keyed
                .clone()
                .oneshot(request.body(axum::body::Body::from("not JSON")).unwrap())
                .await
                .unwrap();
            if header == Some("Bearer incoming-key") {
                assert_eq!(
                    response.status(),
                    422,
                    "authorized request reaches JSON handler"
                );
            } else {
                assert_eq!(response.status(), 401);
                let bytes = axum::body::to_bytes(response.into_body(), LIMIT)
                    .await
                    .unwrap();
                assert_eq!(bytes.as_ref(), br#"{"error":"Unauthorized"}"#);
            }
        }
        let response = keyed
            .oneshot(
                axum::http::Request::builder()
                    .uri("/v1/models")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200, "models remains unprotected");
        let response = router(bridge, &MockServerConfig::default())
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from("not JSON"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            422,
            "unkeyed bridge still reaches handler"
        );
    }

    #[tokio::test]
    async fn json_rejections_match_fastapi_statuses() {
        use tower::ServiceExt;
        let bridge = Arc::new(Bridge {
            client: reqwest::Client::builder().no_proxy().build().unwrap(),
            token: "fake".into(),
            account: "fake".into(),
            model: "gpt-6-luna".into(),
            upstream: None,
        });
        let valid = br#"{"model":"gpt-6-luna","messages":[]}"#.as_slice();
        for (content_type, body, expected) in [
            (None, valid, 422),
            (Some("application / json"), valid, 422),
            (Some("application/ json"), valid, 422),
            (Some("application/json"), b"{".as_slice(), 422),
            (Some("application/json"), &[0xff][..], 400),
        ] {
            let mut request = axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions");
            if let Some(content_type) = content_type {
                request = request.header("content-type", content_type);
            }
            let response = router(bridge.clone(), &MockServerConfig::default())
                .oneshot(request.body(axum::body::Body::from(body.to_vec())).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), expected, "content_type={content_type:?}");
        }
    }

    #[tokio::test]
    async fn models_and_errors() {
        use tower::ServiceExt;
        let b = Arc::new(Bridge {
            client: reqwest::Client::new(),
            token: "fake".into(),
            account: "fake".into(),
            model: "gpt-6-luna".into(),
            #[cfg(test)]
            upstream: None,
        });
        let response = router(b, &MockServerConfig::default())
            .oneshot(
                axum::http::Request::builder()
                    .uri("/v1/models")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let bytes = axum::body::to_bytes(response.into_body(), LIMIT)
            .await
            .unwrap();
        let j: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            j,
            json!({"object":"list","data":[{"id":"gpt-6-luna","object":"model","created":0,"owned_by":"chatgpt"}]})
        );
        assert_eq!(
            error(
                axum::http::StatusCode::TOO_MANY_REQUESTS,
                "upstream rejected"
            )
            .status(),
            429
        );
    }

    #[test]
    fn mixed_frames_refusal_and_incomplete_calls() {
        let mut frames = Frames::default();
        let events = frames
            .push(b"data: {\"type\":\"a\"}\r\n\r\ndata: {\"type\":\"b\"}\n\n")
            .unwrap();
        assert_eq!(events.len(), 2);
        let response = json!({"id":"r","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"function_call","call_id":"c","name":"bash","arguments":"{}"},{"type":"message","content":[{"type":"refusal","refusal":"Cannot comply"}]}],"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}});
        let a = aggregate(&response, "gpt-6-luna");
        assert_eq!(a["choices"][0]["message"]["tool_calls"][0]["id"], "c");
        assert_eq!(a["choices"][0]["message"]["refusal"], "Cannot comply");
        assert_eq!(a["choices"][0]["finish_reason"], "length");
        assert!(
            finish_reason(
                &json!({"status":"incomplete","incomplete_details":{"reason":"unknown"}}),
                false
            )
            .is_err()
        );
        assert_eq!(
            finish_reason(
                &json!({"status":"incomplete","incomplete_details":{"reason":"content_filter"}}),
                false
            )
            .unwrap(),
            "content_filter"
        );
        assert_eq!(
            message_text(&json!([{"type":"text","text":"a"},{"type":"text","text":"b"}])).unwrap(),
            Some("ab".into())
        );
        let mut c = Conversion::default();
        let out = c.event(
            &json!({"type":"response.refusal.delta","delta":"no"}),
            "gpt-6-luna",
            false,
        );
        assert_eq!(out[0]["choices"][0]["delta"]["refusal"], "no");
        for i in 0..129 {
            c.event(&json!({"type":"response.output_item.added","item":{"type":"function_call","id":i.to_string(),"call_id":i.to_string(),"name":"bash"}}), "gpt-6-luna", false);
        }
        assert!(c.failed);
        assert_eq!(c.calls.len(), 128);
    }

    async fn post_fixture(status: u16, wire: &str, streaming: bool) -> (u16, String) {
        use tower::ServiceExt;
        let wire = wire.to_owned();
        let upstream = Router::new().route(
            "/",
            post(
                move |headers: axum::http::HeaderMap, Json(body): Json<Value>| {
                    let wire = wire.clone();
                    async move {
                        assert_eq!(headers["authorization"], "Bearer fake");
                        assert_eq!(headers["chatgpt-account-id"], "account");
                        assert_eq!(body["stream"], true);
                        assert_eq!(body["store"], false);
                        assert!(body["input"].is_array());
                        assert!(body.get("max_output_tokens").is_none());
                        (
                            axum::http::StatusCode::from_u16(status).unwrap(),
                            [("content-type", "text/event-stream")],
                            wire,
                        )
                    }
                },
            ),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
        let b = Arc::new(Bridge {
            client: reqwest::Client::builder().no_proxy().build().unwrap(),
            token: "fake".into(),
            account: "account".into(),
            model: "gpt-6-luna".into(),
            upstream: Some(format!("http://{address}/")),
        });
        let request = json!({"model":"gpt-6-luna","messages":[{"role":"user","content":[{"type":"text","text":"ok"}]}],"stream":streaming,"stream_options":{"include_usage":true},"max_completion_tokens":256});
        let response = router(b, &MockServerConfig::default())
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(request.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status().as_u16();
        let bytes = axum::body::to_bytes(response.into_body(), LIMIT)
            .await
            .unwrap();
        task.abort();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    #[test]
    fn parameterless_tools_and_wrong_shapes() {
        let request = json!({"model":"gpt-6-luna","messages":[{"role":"user","content":"time"}],"tools":[{"type":"function","function":{"name":"get_time"}}]});
        let r: ChatRequest = serde_json::from_value(request.clone()).unwrap();
        let upstream = translate(&r).unwrap();
        assert_eq!(
            upstream["tools"][0]["parameters"],
            json!({"type":"object","properties":{},"additionalProperties":false})
        );
        for invalid in [Value::Null, json!([]), json!("object"), json!(7)] {
            let mut request = request.clone();
            request["tools"][0]["function"]["parameters"] = invalid;
            let r: ChatRequest = serde_json::from_value(request).unwrap();
            assert_eq!(translate(&r).unwrap_err(), "invalid function definition");
        }
    }

    #[tokio::test]
    async fn malformed_terminal_missing_usage_and_nested_calls() {
        let wire = "data: {\"type\":\"response.completed\"}\n\n";
        let (status, raw) = post_fixture(200, wire, false).await;
        assert_eq!(status, 502);
        assert!(raw.contains("malformed upstream terminal"));
        let (_, raw) = post_fixture(200, wire, true).await;
        assert!(raw.contains("malformed upstream terminal"));
        assert!(!raw.contains("[DONE]"));
        let response = json!({"id":"r","status":"completed","output":[]});
        let wire = format!(
            "data: {}\n\n",
            json!({"type":"response.completed","response":response})
        );
        for stream in [true, false] {
            let (_, raw) = post_fixture(200, &wire, stream).await;
            assert!(!raw.contains("usage"));
            assert!(!raw.contains("prompt_tokens"));
        }
        assert_eq!(
            usage(&json!({"input_tokens":2})),
            json!({"prompt_tokens":2})
        );
        let r: ChatRequest = serde_json::from_value(json!({"model":"gpt-6-luna","messages":[{"role":"assistant","tool_calls":{"id":"lost","type":"function"}}]})).unwrap();
        assert_eq!(translate(&r).unwrap_err(), "tool_calls must be an array");
        let r: ChatRequest = serde_json::from_value(json!({"model":"gpt-6-luna","messages":[{"role":"user","content":"ok","extra":"lost"}]})).unwrap();
        assert!(translate(&r).is_err());
    }

    #[tokio::test]
    async fn cli_bind_admission() {
        use clap::Parser;
        let config =
            MockServerConfig::try_parse_from(["mock", "--codex-bridge", "--bind", "0.0.0.0"])
                .unwrap();
        assert!(config.codex_bridge);
        assert_eq!(config.host, "0.0.0.0");
        assert!(
            serve(&config)
                .await
                .unwrap_err()
                .to_string()
                .contains("specific trusted bind")
        );
        let config = MockServerConfig::try_parse_from(["mock", "--codex-bridge"]).unwrap();
        assert_eq!(config.host, "127.0.0.1");
    }

    #[tokio::test]
    async fn post_tool_refusal_and_rejection() {
        use tower::ServiceExt;
        let response = json!({"id":"r","status":"completed","output":[{"type":"function_call","call_id":"call_a","name":"bash","arguments":"{}"}],"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}});
        let events = [
            json!({"type":"response.output_item.added","item":{"id":"fc_a","call_id":"call_a","type":"function_call","name":"bash"}}),
            json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","delta":"{}"}),
            json!({"type":"response.completed","response":response}),
        ];
        let wire = events
            .iter()
            .map(|e| format!("data: {e}\n\n"))
            .collect::<String>();
        let (_, raw) = post_fixture(200, &wire, true).await;
        assert!(raw.contains("tool_calls"));
        assert!(raw.contains("call_a"));
        assert!(raw.contains("bash"));
        let (_, raw) = post_fixture(200, &wire, false).await;
        let j: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(
            j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            "{}"
        );
        let wire = format!(
            "data: {}\n\ndata: {}\n\n",
            json!({"type":"response.refusal.delta","delta":"no"}),
            json!({"type":"response.completed","response":{"id":"r","status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"no"}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}})
        );
        for streaming in [true, false] {
            let (_, raw) = post_fixture(200, &wire, streaming).await;
            assert!(raw.contains("refusal"));
        }
        let b = Arc::new(Bridge {
            client: reqwest::Client::new(),
            token: "fake".into(),
            account: "fake".into(),
            model: "gpt-6-luna".into(),
            upstream: None,
        });
        let response = router(b, &MockServerConfig::default())
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from("{invalid secret text"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 422);
        let raw = axum::body::to_bytes(response.into_body(), LIMIT)
            .await
            .unwrap();
        let j: Value = serde_json::from_slice(&raw).unwrap();
        assert!(j["error"].is_object());
        assert!(!String::from_utf8_lossy(&raw).contains("secret text"));
    }

    #[tokio::test]
    async fn post_wire_success_errors_and_truncation() {
        let response = json!({"id":"r","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"雪"}]}],"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}});
        let wire = format!(
            "data: {}\r\n\r\ndata: {}\n\n",
            json!({"type":"response.output_text.delta","delta":"雪"}),
            json!({"type":"response.completed","response":response})
        );
        let (status, raw) = post_fixture(200, &wire, true).await;
        assert_eq!(status, 200);
        assert!(raw.contains("chat.completion.chunk"));
        assert!(raw.contains("雪"));
        assert!(raw.contains("prompt_tokens"));
        assert!(raw.contains("[DONE]"));
        let (status, raw) = post_fixture(200, &wire, false).await;
        assert_eq!(status, 200);
        let j: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(j["choices"][0]["message"]["content"], "雪");
        assert_eq!(j["usage"]["total_tokens"], 3);
        for code in [400, 429, 503] {
            let (status, raw) = post_fixture(code, "secret upstream diagnostic", false).await;
            assert_eq!(status, code);
            assert!(!raw.contains("secret upstream"));
            assert!(serde_json::from_str::<Value>(&raw).unwrap()["error"].is_object());
        }
        let (status, raw) =
            post_fixture(200, "data: {\"type\":\"response.created\"}\n\n", false).await;
        assert_eq!(status, 502);
        assert!(raw.contains("without completion"));
        let (_, raw) = post_fixture(200, "data: {\"type\":\"response.created\"}\n\n", true).await;
        assert!(raw.contains("without completion"));
        assert!(!raw.contains("[DONE]"));
    }

    /// The bridge builds its own router, so `--access-logs` must be layered
    /// there as well; otherwise the flag is silently inert under
    /// `--codex-bridge`.
    #[test]
    fn access_logs_cover_the_bridge_router() {
        use tower::ServiceExt;
        let bridge = Arc::new(Bridge {
            client: reqwest::Client::builder().no_proxy().build().unwrap(),
            token: "fake".into(),
            account: "fake".into(),
            model: "gpt-6-luna".into(),
            upstream: None,
        });
        let config = MockServerConfig {
            access_logs: true,
            ..MockServerConfig::default()
        };
        let (response, logs) = crate::tracing_capture::capture_logs(|| {
            // A current-thread runtime keeps the request on this thread, where
            // the thread-local capture subscriber is installed.
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("current-thread runtime");
            runtime
                .block_on(
                    router(bridge, &config).oneshot(
                        axum::http::Request::builder()
                            .uri("/health")
                            .body(axum::body::Body::empty())
                            .unwrap(),
                    ),
                )
                .unwrap()
        });
        assert_eq!(response.status(), 200);
        assert!(logs.contains("path=/health"), "{logs}");
        assert!(logs.contains("status=200"), "{logs}");
    }

    /// Exchange ids come from the mock's per-call request-id scheme: one id
    /// spans an exchange's request, upstream and completion lines, and the
    /// next exchange is named by the next call rather than by fresh entropy.
    ///
    /// Runs in a fresh process: it reads the process-wide callsite interest
    /// cache, which other bridge tests populate without a subscriber.
    #[test]
    fn exchange_ids_follow_the_mock_request_id_scheme() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(exchange_ids_follow_the_mock_request_id_scheme)
            ),
            &[],
        ) {
            return;
        }
        let response = json!({"id":"r","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}});
        let wire = format!(
            "data: {}\n\n",
            json!({"type":"response.completed","response":response})
        );
        let (statuses, logs) = crate::tracing_capture::capture_logs(|| {
            // A current-thread runtime keeps the bridge, its upstream fixture
            // and the streamed completion on the capturing thread.
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("current-thread runtime");
            runtime.block_on(async {
                [
                    post_fixture(200, &wire, false).await.0,
                    post_fixture(200, &wire, true).await.0,
                ]
            })
        });
        assert_eq!(statuses, [200, 200], "{logs}");
        let ids: Vec<&str> = logs
            .lines()
            .filter(|line| line.contains("Codex exchange"))
            .map(|line| {
                line.split("exchange=")
                    .nth(1)
                    .and_then(|field| field.split_whitespace().next())
                    .expect("every exchange line carries its id")
                    .trim_matches('"')
            })
            .collect();
        // Request, upstream and completion metadata for each exchange.
        assert_eq!(ids.len(), 6, "{logs}");
        let (first, second) = ids.split_at(3);
        assert!(first.iter().all(|id| *id == first[0]), "{logs}");
        assert!(second.iter().all(|id| *id == second[0]), "{logs}");
        assert_ne!(first[0], second[0], "{logs}");
        for id in [first[0], second[0]] {
            let sequence = id
                .strip_prefix("codex-")
                .expect("the mock request-id family prefix");
            assert_eq!(sequence.len(), 16, "{id}");
            assert!(
                sequence.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "{id}"
            );
        }
    }
}
