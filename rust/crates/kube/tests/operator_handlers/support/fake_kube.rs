// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A kube::Client HTTP transport with one object store, real RFC patch
//! semantics, optimistic resource versions, and scripted failure responses.
//! No Kubernetes credentials or external service are used.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    task::JoinHandle,
};

/// (group, version, plural, namespace, name), with empty namespace for cluster scope.
pub type ObjectKey = (String, String, String, String, String);

/// Initialize the fixture's TLS provider before constructing a kube client.
/// The workspace builds both Rustls providers; selecting one is idempotent
/// process setup, not a test of global provider state.
pub fn initialize_crypto_provider() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
}

/// One request observed at the actual HTTP boundary.
#[derive(Clone, Debug)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub body: Value,
    content_type: String,
}

impl Request {
    /// The exact merge/delete RV precondition or JSON-patch RV test value.
    pub fn resource_version_precondition(&self) -> Option<&Value> {
        self.body
            .pointer("/metadata/resourceVersion")
            .or_else(|| self.body.pointer("/preconditions/resourceVersion"))
            .or_else(|| {
                self.body
                    .as_array()
                    .and_then(|ops| {
                        ops.iter().find(|op| {
                            op["op"] == "test" && op["path"] == "/metadata/resourceVersion"
                        })
                    })
                    .and_then(|op| op.get("value"))
            })
    }
}

type Observer = Arc<dyn Fn(&Request) + Send + Sync>;

struct Reply {
    method: Option<String>,
    path: Option<String>,
    /// Match only requests whose body carries this JSON pointer (any value).
    require_pointer: Option<String>,
    code: u16,
    body: Value,
    /// Apply the request to the store before answering (a lost response to a
    /// committed write), instead of replacing it outright.
    apply: bool,
    /// Stay registered after matching instead of being consumed — endpoints
    /// whose answer must survive repeated requests (a discovery document an
    /// observer rescans on every CRD event).
    persist: bool,
}

#[derive(Default)]
struct State {
    objects: BTreeMap<ObjectKey, Value>,
    requests: Vec<Request>,
    /// The response code each request received, aligned with `requests`.
    codes: Vec<u16>,
    replies: VecDeque<Reply>,
    revision: u64,
    observer: Option<Observer>,
}

/// A loopback apiserver whose lifetime is bounded by this handle.
pub struct FakeKube {
    client: kube::Client,
    url: String,
    state: Arc<Mutex<State>>,
    server: JoinHandle<()>,
}

impl Drop for FakeKube {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl FakeKube {
    /// Start the HTTP server on an ephemeral loopback port.
    pub async fn start() -> Self {
        initialize_crypto_provider();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(State::default()));
        let server_state = Arc::clone(&state);
        let server = tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                let request = read_request(&mut stream).await;
                let (code, body, observer) = {
                    let mut state = server_state.lock().unwrap();
                    state.requests.push(request.clone());
                    let index = state.requests.len() - 1;
                    let (code, body) = if let Some(index) = state.replies.iter().position(|reply| {
                        reply.method.as_deref().is_none_or(|m| m == request.method)
                            && reply
                                .path
                                .as_deref()
                                .is_none_or(|p| p == request.path.split('?').next().unwrap_or(""))
                            && reply
                                .require_pointer
                                .as_deref()
                                .is_none_or(|p| request.body.pointer(p).is_some())
                    }) {
                        let (code, body, apply, persist) = {
                            let reply = &state.replies[index];
                            (reply.code, reply.body.clone(), reply.apply, reply.persist)
                        };
                        if !persist {
                            state.replies.remove(index);
                        }
                        if apply {
                            apply_request(&mut state, &request);
                        }
                        (code, body)
                    } else {
                        apply_request(&mut state, &request)
                    };
                    let requests_len = state.requests.len();
                    state.codes.resize_with(requests_len, || 0);
                    state.codes[index] = code;
                    (code, body, state.observer.clone())
                };
                if let Some(observer) = observer {
                    observer(&request);
                }
                write_response(&mut stream, code, &body).await;
            }
        });
        let client = kube::Client::try_from(kube::Config::new(
            format!("http://{address}").parse().unwrap(),
        ))
        .unwrap();
        Self {
            client,
            url: format!("http://{address}"),
            state,
            server,
        }
    }

    /// The loopback endpoint for exercising real client configuration paths.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// The real kube client pointed at this server.
    pub fn client(&self) -> kube::Client {
        self.client.clone()
    }

    /// Seed a served object, preserving its authored metadata.
    pub fn insert(
        &self,
        group: &str,
        version: &str,
        plural: &str,
        namespace: &str,
        name: &str,
        body: Value,
    ) {
        self.handle()
            .insert(group, version, plural, namespace, name, body);
    }

    /// A clonable mutation handle, for `observe` callbacks that must move
    /// into the `'static` observer: a concurrent-effect test mutates the
    /// store at an exact request boundary through this.
    pub fn handle(&self) -> Handle {
        Handle {
            state: Arc::clone(&self.state),
        }
    }

    /// Inspect the current stored object after real create/patch/delete calls.
    pub fn get(&self, key: &ObjectKey) -> Option<Value> {
        self.state.lock().unwrap().objects.get(key).cloned()
    }

    /// All requests, in arrival order, including bodies and query strings.
    pub fn requests(&self) -> Vec<Request> {
        self.state.lock().unwrap().requests.clone()
    }

    /// `(method, path, response code)` per request, in arrival order — the
    /// wire trace for diagnosing a failed expectation.
    pub fn trace(&self) -> Vec<(String, String, u16)> {
        let state = self.state.lock().unwrap();
        state
            .requests
            .iter()
            .enumerate()
            .map(|(index, request)| {
                (
                    request.method.clone(),
                    request.path.clone(),
                    state.codes.get(index).copied().unwrap_or(0),
                )
            })
            .collect()
    }

    /// Observe each request before its response becomes visible to the client.
    /// The callback runs outside the object-store lock, so tests can snapshot
    /// disk/index publication at an exact Kubernetes effect boundary.
    pub fn observe(&self, observer: impl Fn(&Request) + Send + Sync + 'static) {
        self.state.lock().unwrap().observer = Some(Arc::new(observer));
    }

    /// Override the next matching request. `None` matches any method/path.
    /// Paths exclude the query string; scripts can cover discovery endpoints.
    pub fn reply(&self, method: Option<&str>, path: Option<&str>, code: u16, body: Value) {
        self.state.lock().unwrap().replies.push_back(Reply {
            method: method.map(str::to_owned),
            path: path.map(str::to_owned),
            require_pointer: None,
            code,
            body,
            apply: false,
            persist: false,
        });
    }

    /// `reply`, but the script stays registered after matching — for
    /// endpoints whose answer must survive repeated requests (a discovery
    /// document an observer rescans on every CRD event).
    pub fn reply_persistent(
        &self,
        method: Option<&str>,
        path: Option<&str>,
        code: u16,
        body: Value,
    ) {
        self.state.lock().unwrap().replies.push_back(Reply {
            method: method.map(str::to_owned),
            path: path.map(str::to_owned),
            require_pointer: None,
            code,
            body,
            apply: false,
            persist: true,
        });
    }

    /// Override the next matching request's RESPONSE while still applying the
    /// request to the store — the acknowledged-but-lost-response race a
    /// custody protocol must survive by re-observation.
    pub fn reply_applied(&self, method: Option<&str>, path: Option<&str>, code: u16, body: Value) {
        self.state.lock().unwrap().replies.push_back(Reply {
            method: method.map(str::to_owned),
            path: path.map(str::to_owned),
            require_pointer: None,
            code,
            body,
            apply: true,
            persist: false,
        });
    }

    /// `reply_applied` narrowed to requests whose body carries `pointer`.
    pub fn reply_applied_when(
        &self,
        method: Option<&str>,
        path: Option<&str>,
        require_pointer: &str,
        code: u16,
        body: Value,
    ) {
        self.state.lock().unwrap().replies.push_back(Reply {
            method: method.map(str::to_owned),
            path: path.map(str::to_owned),
            require_pointer: Some(require_pointer.to_owned()),
            code,
            body,
            apply: true,
            persist: false,
        });
    }
}

/// The clonable store-mutation half of [`FakeKube`], for observer callbacks.
#[derive(Clone)]
pub struct Handle {
    state: Arc<Mutex<State>>,
}

impl Handle {
    /// Read the currently stored object after real create/patch/delete calls.
    ///
    /// Observer callbacks need to inspect the persisted object mid-handler —
    /// for example to prove a terminal phase was committed *before* a shutdown
    /// request was issued — and they cannot borrow the owning [`FakeKube`] from
    /// inside such a callback, so the read half belongs here as well as on the
    /// owning handle.
    pub fn get(&self, key: &ObjectKey) -> Option<Value> {
        self.state.lock().unwrap().objects.get(key).cloned()
    }

    /// Seed or replace a served object, preserving its authored metadata.
    pub fn insert(
        &self,
        group: &str,
        version: &str,
        plural: &str,
        namespace: &str,
        name: &str,
        mut body: Value,
    ) {
        let mut state = self.state.lock().unwrap();
        state.revision += 1;
        body["metadata"]["name"] = json!(name);
        if !namespace.is_empty() {
            body["metadata"]["namespace"] = json!(namespace);
        }
        if body["metadata"].get("resourceVersion").is_none() {
            body["metadata"]["resourceVersion"] = json!(state.revision.to_string());
        }
        if let Some(rv) = body["metadata"]["resourceVersion"]
            .as_str()
            .and_then(|v| v.parse::<u64>().ok())
        {
            state.revision = state.revision.max(rv);
        }
        state.objects.insert(
            (
                group.into(),
                version.into(),
                plural.into(),
                namespace.into(),
                name.into(),
            ),
            body,
        );
    }
}

fn status(code: u16) -> Value {
    json!({"apiVersion":"v1","kind":"Status","status":if code < 400 {"Success"} else {"Failure"},
        "reason":match code {404=>"NotFound",409=>"Conflict",422=>"UnprocessableEntity",_=>"Scripted"},
        "message":"fake apiserver response","code":code})
}

fn parse_key(path: &str) -> Option<(ObjectKey, bool)> {
    let parts: Vec<_> = path
        .split('?')
        .next()?
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    let (group, version, tail) = match parts.as_slice() {
        ["api", version, tail @ ..] => ("", *version, tail),
        ["apis", group, version, tail @ ..] => (*group, *version, tail),
        _ => return None,
    };
    let (namespace, plural, name, status) = match tail {
        ["namespaces", namespace, plural, rest @ ..] => (
            *namespace,
            *plural,
            rest.first().copied().unwrap_or(""),
            rest.get(1) == Some(&"status"),
        ),
        [plural, rest @ ..] => (
            "",
            *plural,
            rest.first().copied().unwrap_or(""),
            rest.get(1) == Some(&"status"),
        ),
        _ => return None,
    };
    Some((
        (
            group.into(),
            version.into(),
            plural.into(),
            namespace.into(),
            name.into(),
        ),
        status,
    ))
}

fn apply_request(state: &mut State, request: &Request) -> (u16, Value) {
    let Some((mut key, _status_subresource)) = parse_key(&request.path) else {
        return (404, status(404));
    };
    match request.method.as_str() {
        "GET" if key.4.is_empty() => {
            let items: Vec<_> = state
                .objects
                .iter()
                .filter(|(candidate, value)| {
                    candidate.0 == key.0
                        && candidate.1 == key.1
                        && candidate.2 == key.2
                        && (key.3.is_empty() || candidate.3 == key.3)
                        && matches_selectors(value, &request.path)
                })
                .map(|(_, value)| value.clone())
                .collect();
            (
                200,
                json!({"apiVersion":if key.0.is_empty() {key.1.clone()} else {format!("{}/{}",key.0,key.1)},
                "kind":"List","metadata":{"resourceVersion":state.revision.to_string()},"items":items}),
            )
        }
        "GET" => state
            .objects
            .get(&key)
            .cloned()
            .map_or_else(|| (404, status(404)), |body| (200, body)),
        "POST" => {
            let Some(name) = request
                .body
                .pointer("/metadata/name")
                .and_then(Value::as_str)
            else {
                return (422, status(422));
            };
            key.4 = name.into();
            if state.objects.contains_key(&key) {
                return (409, status(409));
            }
            state.revision += 1;
            let mut body = request.body.clone();
            body["metadata"]["resourceVersion"] = json!(state.revision.to_string());
            if body["metadata"].get("uid").is_none() {
                body["metadata"]["uid"] = json!(format!("fake-uid-{}", state.revision));
            }
            if !key.3.is_empty() {
                body["metadata"]["namespace"] = json!(key.3);
            }
            if !request.path.contains("dryRun=All") {
                state.objects.insert(key, body.clone());
            }
            (201, body)
        }
        "DELETE" => {
            let Some(existing) = state.objects.get(&key) else {
                return (404, status(404));
            };
            for (precondition, field) in [("uid", "uid"), ("resourceVersion", "resourceVersion")] {
                if let Some(expected) = request
                    .body
                    .get("preconditions")
                    .and_then(|p| p.get(precondition))
                    && existing["metadata"].get(field) != Some(expected)
                {
                    return (409, status(409));
                }
            }
            // Real apiserver semantics: a finalizer holds the object in a
            // terminating state instead of removing it.
            let finalizers = existing
                .pointer("/metadata/finalizers")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if !finalizers.is_empty() && existing.pointer("/metadata/deletionTimestamp").is_none() {
                let mut terminating = existing.clone();
                state.revision += 1;
                terminating["metadata"]["deletionTimestamp"] = json!("2026-10-20T00:00:00Z");
                terminating["metadata"]["resourceVersion"] = json!(state.revision.to_string());
                state.objects.insert(key, terminating.clone());
                return (200, terminating);
            }
            state.objects.remove(&key);
            (200, status(200))
        }
        "PUT" => {
            let Some(existing) = state.objects.get(&key) else {
                return (404, status(404));
            };
            // Replace carries the writer's resourceVersion as an optimistic
            // concurrency precondition.
            if let Some(expected) = request.body.pointer("/metadata/resourceVersion")
                && existing.pointer("/metadata/resourceVersion") != Some(expected)
            {
                return (409, status(409));
            }
            state.revision += 1;
            let mut body = request.body.clone();
            body["metadata"]["resourceVersion"] = json!(state.revision.to_string());
            if body["metadata"].get("uid").is_none() {
                body["metadata"]["uid"] = existing["metadata"]["uid"].clone();
            }
            state.objects.insert(key, body.clone());
            (200, body)
        }
        "PATCH" => {
            let Some(existing) = state.objects.get(&key) else {
                return (404, status(404));
            };
            let mut updated = existing.clone();
            if request
                .content_type
                .starts_with("application/json-patch+json")
            {
                let Ok(ops) = serde_json::from_value::<json_patch::Patch>(request.body.clone())
                else {
                    return (422, status(422));
                };
                if json_patch::patch(&mut updated, &ops).is_err() {
                    return (422, status(422));
                }
            } else {
                if let Some(expected) = request.body.pointer("/metadata/resourceVersion")
                    && updated.pointer("/metadata/resourceVersion") != Some(expected)
                {
                    return (409, status(409));
                }
                json_patch::merge(&mut updated, &request.body);
            }
            state.revision += 1;
            updated["metadata"]["resourceVersion"] = json!(state.revision.to_string());
            // Real apiserver semantics: removing the last finalizer of a
            // terminating object deletes it.
            let still_held = updated
                .pointer("/metadata/finalizers")
                .and_then(Value::as_array)
                .is_some_and(|finalizers| !finalizers.is_empty())
                || updated.pointer("/metadata/deletionTimestamp").is_none();
            if still_held {
                state.objects.insert(key, updated.clone());
            } else {
                state.objects.remove(&key);
            }
            (200, updated)
        }
        _ => (405, status(405)),
    }
}

fn matches_selectors(body: &Value, path: &str) -> bool {
    let Some((_, query)) = path.split_once('?') else {
        return true;
    };
    for pair in query.split('&') {
        let Some((kind, expression)) = pair.split_once('=') else {
            continue;
        };
        if kind != "labelSelector" && kind != "fieldSelector" {
            continue;
        }
        for selector in decode_query(expression).split(',') {
            let (name, expected, unequal) = if let Some((name, value)) = selector.split_once("!=") {
                (name, Some(value), true)
            } else if let Some((name, value)) = selector
                .split_once("==")
                .or_else(|| selector.split_once('='))
            {
                (name, Some(value), false)
            } else {
                (selector, None, false)
            };
            let actual = if kind == "labelSelector" {
                body.pointer("/metadata/labels")
                    .and_then(|m| m.get(name))
                    .and_then(Value::as_str)
            } else {
                match name {
                    "metadata.name" => body.pointer("/metadata/name").and_then(Value::as_str),
                    "metadata.namespace" => {
                        body.pointer("/metadata/namespace").and_then(Value::as_str)
                    }
                    _ => None,
                }
            };
            let matches = expected.map_or_else(|| actual.is_some(), |value| actual == Some(value));
            if matches == unequal {
                return false;
            }
        }
    }
    true
}

fn decode_query(value: &str) -> String {
    let mut bytes = Vec::new();
    let source = value.as_bytes();
    let mut index = 0;
    while index < source.len() {
        if source[index] == b'%'
            && index + 2 < source.len()
            && let (Some(high), Some(low)) = (
                (source[index + 1] as char).to_digit(16),
                (source[index + 2] as char).to_digit(16),
            )
        {
            bytes.push((high * 16 + low) as u8);
            index += 3;
        } else {
            bytes.push(if source[index] == b'+' {
                b' '
            } else {
                source[index]
            });
            index += 1;
        }
    }
    String::from_utf8(bytes).unwrap()
}

async fn read_request(stream: &mut TcpStream) -> Request {
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (header_end, content_length) = loop {
        let read = stream.read(&mut chunk).await.unwrap();
        assert_ne!(read, 0);
        bytes.extend_from_slice(&chunk[..read]);
        assert!(
            bytes.len() <= 16 * 1024 * 1024,
            "fake HTTP request exceeds its test bound"
        );
        if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
            let headers = std::str::from_utf8(&bytes[..end]).unwrap();
            let length = headers
                .lines()
                .find_map(|line| {
                    line.split_once(':')
                        .filter(|(key, _)| key.eq_ignore_ascii_case("content-length"))
                        .map(|(_, value)| value.trim().parse::<usize>().unwrap())
                })
                .unwrap_or(0);
            assert!(length <= 16 * 1024 * 1024);
            break (end + 4, length);
        }
        assert!(
            bytes.len() <= 64 * 1024,
            "fake HTTP header exceeds its test bound"
        );
    };
    while bytes.len() < header_end + content_length {
        let read = stream.read(&mut chunk).await.unwrap();
        assert_ne!(read, 0);
        bytes.extend_from_slice(&chunk[..read]);
    }
    let headers = std::str::from_utf8(&bytes[..header_end]).unwrap();
    let mut line = headers.lines().next().unwrap().split_whitespace();
    let method = line.next().unwrap().to_owned();
    let path = line.next().unwrap().to_owned();
    let content_type = headers
        .lines()
        .find_map(|line| {
            line.split_once(':')
                .filter(|(key, _)| key.eq_ignore_ascii_case("content-type"))
                .map(|(_, value)| value.trim().to_owned())
        })
        .unwrap_or_default();
    let body = if content_length == 0 {
        Value::Null
    } else {
        serde_json::from_slice(&bytes[header_end..header_end + content_length]).unwrap()
    };
    Request {
        method,
        path,
        body,
        content_type,
    }
}

async fn write_response(stream: &mut TcpStream, code: u16, body: &Value) {
    let payload = serde_json::to_vec(body).unwrap();
    let header = format!(
        "HTTP/1.1 {code} response\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(header.as_bytes()).await.unwrap();
    stream.write_all(&payload).await.unwrap();
    stream.shutdown().await.unwrap();
}

/// A finite request/response script for focused identity/error-path tests.
/// Unlike FakeKube this has no store; it exits after the final response.
pub async fn scripted_transport(
    replies: Vec<(u16, Value)>,
) -> (kube::Client, JoinHandle<Vec<(String, Value)>>) {
    initialize_crypto_provider();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let mut requests = Vec::new();
        for (code, response) in replies {
            let (mut stream, _) = listener.accept().await.unwrap();
            let request = read_request(&mut stream).await;
            requests.push((
                format!("{} {} HTTP/1.1", request.method, request.path),
                request.body,
            ));
            write_response(&mut stream, code, &response).await;
        }
        requests
    });
    let client = kube::Client::try_from(kube::Config::new(
        format!("http://{address}").parse().unwrap(),
    ))
    .unwrap();
    (client, server)
}
