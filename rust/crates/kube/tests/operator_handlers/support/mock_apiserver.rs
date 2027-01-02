// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A scripted in-process apiserver for the preflight integration suites.
//!
//! The preflight checks talk to a real `kube::Client`; these suites run it
//! against a `tower::service_fn` mock that routes on (method, path) and
//! answers with scripted responses, so the exercised request-building and
//! error-decoding paths are the production ones. A request with no scripted
//! route fails the test loudly rather than falling through to a default
//! answer.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

/// One request the mock has seen: method, path, decoded query, and body.
#[derive(Clone, Debug)]
#[allow(dead_code)] // fields exist for per-suite assertions; not all suites use all of them
pub struct RecordedRequest {
    /// HTTP method.
    pub method: String,
    /// Request path (no query).
    pub path: String,
    /// Decoded query parameters.
    pub query: BTreeMap<String, String>,
    /// The request body, decoded as JSON when possible.
    pub body: Option<Value>,
}

/// A scripted route response.
#[derive(Clone)]
pub enum Response {
    /// A 200 with a JSON body.
    Json(Value),
    /// An apiserver-style error Status body with the given code, reason, and
    /// message.
    Status(u16, String, String),
}

impl Response {
    /// An error Status response.
    pub fn status(code: u16, reason: &str, message: &str) -> Self {
        Self::Status(code, reason.to_owned(), message.to_owned())
    }
}

/// A body-aware responder for routes whose answer depends on the request
/// (e.g. a SelfSubjectAccessReview whose verdict varies by verb).
pub type Responder = Arc<
    dyn Fn(&str, &str, &BTreeMap<String, String>, Option<&Value>) -> Option<Response> + Send + Sync,
>;

/// The recorded requests plus the route table.
pub struct Mock {
    routes: BTreeMap<String, Response>,
    responder: Option<Responder>,
    /// Every request the mock has answered, in order.
    pub recorded: Arc<Mutex<Vec<RecordedRequest>>>,
}

impl Mock {
    /// A mock with the given `(method, path, response)` routes.
    pub fn new(routes: Vec<(&'static str, &'static str, Response)>) -> Self {
        Self {
            routes: routes
                .into_iter()
                .map(|(method, path, response)| (format!("{method} {path}"), response))
                .collect(),
            responder: None,
            recorded: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Attach a body-aware responder consulted when no static route matches.
    pub fn with_responder(mut self, responder: Responder) -> Self {
        self.responder = Some(responder);
        self
    }

    /// Build the `kube::Client` over this router.
    pub fn client(&self) -> kube::Client {
        let routes = Arc::new(self.routes.clone());
        let responder = self.responder.clone();
        let recorded = self.recorded.clone();
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let routes = routes.clone();
            let responder = responder.clone();
            let recorded = recorded.clone();
            async move {
                let (parts, body) = request.into_parts();
                let body_bytes = http_body_util::BodyExt::collect(body)
                    .await
                    .map(|collected| collected.to_bytes())
                    .unwrap_or_default();
                let query = parse_query(parts.uri.query().unwrap_or(""));
                let body_json = serde_json::from_slice(&body_bytes).ok();
                recorded.lock().unwrap().push(RecordedRequest {
                    method: parts.method.to_string(),
                    path: parts.uri.path().to_owned(),
                    query: query.clone(),
                    body: body_json.clone(),
                });
                let key = format!("{} {}", parts.method, parts.uri.path());
                let dynamic = responder.as_ref().and_then(|respond| {
                    respond(
                        parts.method.as_str(),
                        parts.uri.path(),
                        &query,
                        body_json.as_ref(),
                    )
                });
                let answer: Result<http::Response<kube::client::Body>, std::convert::Infallible> =
                    match routes.get(&key).or(dynamic.as_ref()) {
                        Some(Response::Json(value)) => Ok(http::Response::new(
                            kube::client::Body::from(serde_json::to_vec(value).unwrap()),
                        )),
                        Some(Response::Status(code, reason, message)) => {
                            let status = json!({
                                "kind": "Status",
                                "apiVersion": "v1",
                                "status": "Failure",
                                "message": message,
                                "reason": reason,
                                "code": code,
                            });
                            Ok(http::Response::builder()
                                .status(*code)
                                .body(kube::client::Body::from(
                                    serde_json::to_vec(&status).unwrap(),
                                ))
                                .unwrap())
                        }
                        None => panic!("unscripted apiserver request: {key}"),
                    };
                answer
            }
        });
        kube::Client::new(service, "test-ns")
    }
}

/// Decode a query string without a form-parsing dependency.
fn parse_query(raw: &str) -> BTreeMap<String, String> {
    raw.split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            (percent_decode(key), percent_decode(value))
        })
        .collect()
}

/// Percent-decode the characters kube's query building encodes (`=`, `,`).
fn percent_decode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let bytes = value.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let Ok(text) = std::str::from_utf8(&bytes[index + 1..index + 3])
            && let Ok(byte) = u8::from_str_radix(text, 16)
        {
            out.push(byte as char);
            index += 3;
            continue;
        }
        out.push(bytes[index] as char);
        index += 1;
    }
    out
}

/// The canned list envelope for a resource list response.
pub fn list_response(items: Vec<Value>) -> Value {
    json!({
        "apiVersion": "v1",
        "metadata": {"resourceVersion": "1"},
        "items": items,
    })
}
